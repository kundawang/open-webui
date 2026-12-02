"""Shared aiohttp ClientSession pool.

Instead of creating a new ClientSession (and TCPConnector) per request,
callers acquire a long-lived session from this module.  The pool manages
a single TCPConnector with configurable limits, enabling TCP/SSL connection
reuse, shared DNS cache, and bounded concurrency.

All pool parameters are configurable via environment variables:
    - AIOHTTP_POOL_CONNECTIONS (default 100) — max total connections
    - AIOHTTP_POOL_CONNECTIONS_PER_HOST (default 30) — per-host limit
    - AIOHTTP_POOL_DNS_TTL (default 300) — DNS cache TTL in seconds
    - AIOHTTP_POOL_TCP_KEEPALIVE (default false) — opt-in TCP keepalive
      for long-idle inference connections (keeps firewall/NAT state alive)
    - AIOHTTP_POOL_KEEPALIVE_IDLE (default 60) — seconds idle before probes
    - AIOHTTP_POOL_KEEPALIVE_INTERVAL (default 10) — seconds between probes
    - AIOHTTP_POOL_KEEPALIVE_COUNT (default 3) — unanswered probes before
      the kernel considers the connection dead

Keepalive is applied through the connector's socket factory, so every
fresh connection (including ones rebuilt after pool eviction) gets the
platform-supported socket options.  Invalid probe values and unsupported
socket options are logged and degraded, never fatal.

Usage:
    from open_webui.utils.session_pool import get_session, cleanup_response

    session = await get_session()
    r = await session.request(...)
    # When done with the *response* (not the session):
    await cleanup_response(r)

IMPORTANT: Callers must NOT close the shared session.  Only the response
needs cleanup.  The session is closed once during application shutdown
via ``close_session()``.
"""

import logging
from typing import Optional

import aiohttp
from open_webui.env import (
    AIOHTTP_CLIENT_STREAM_IDLE_TIMEOUT,
    AIOHTTP_CLIENT_TIMEOUT,
    AIOHTTP_POOL_CONNECTIONS,
    AIOHTTP_POOL_CONNECTIONS_PER_HOST,
    AIOHTTP_POOL_DNS_TTL,
    AIOHTTP_POOL_KEEPALIVE_COUNT,
    AIOHTTP_POOL_KEEPALIVE_IDLE,
    AIOHTTP_POOL_KEEPALIVE_INTERVAL,
    AIOHTTP_POOL_TCP_KEEPALIVE,
)
from open_webui.utils.misc import stream_chunks_handler
from open_webui.utils.tcp_keepalive import (
    KeepaliveSettings,
    describe_settings,
    make_keepalive_socket_factory,
)

log = logging.getLogger(__name__)

_session: Optional[aiohttp.ClientSession] = None

_CLIENT_TIMEOUT = aiohttp.ClientTimeout(total=AIOHTTP_CLIENT_TIMEOUT)
_CLIENT_STREAM_TIMEOUT = aiohttp.ClientTimeout(
    total=AIOHTTP_CLIENT_TIMEOUT,
    sock_read=AIOHTTP_CLIENT_STREAM_IDLE_TIMEOUT,
)

# Validated keepalive configuration captured at process start (env.py parses
# and validates the environment).  Tests and callers can pass an explicit
# KeepaliveSettings to build_connector() without touching process env.
_KEEPALIVE_SETTINGS: KeepaliveSettings = KeepaliveSettings(
    enabled=AIOHTTP_POOL_TCP_KEEPALIVE,
    idle=AIOHTTP_POOL_KEEPALIVE_IDLE,
    interval=AIOHTTP_POOL_KEEPALIVE_INTERVAL,
    count=AIOHTTP_POOL_KEEPALIVE_COUNT,
)


def get_client_timeout(stream: bool = False) -> aiohttp.ClientTimeout:
    return _CLIENT_STREAM_TIMEOUT if stream else _CLIENT_TIMEOUT


def build_connector(keepalive: Optional[KeepaliveSettings] = None) -> aiohttp.TCPConnector:
    """Build the pool's TCPConnector with the configured limits and keepalive.

    ``keepalive`` defaults to the process-wide settings parsed from the
    environment.  When keepalive is disabled (the default) no socket
    factory is installed, so connector behavior is identical to before.
    When enabled, every socket created by the connector (including
    connection rebuilds) is configured with the platform-supported
    keepalive options; unsupported options degrade with a warning.
    """
    settings = keepalive if keepalive is not None else _KEEPALIVE_SETTINGS
    connector_kwargs = {
        'ttl_dns_cache': AIOHTTP_POOL_DNS_TTL,
        'enable_cleanup_closed': True,
    }
    if AIOHTTP_POOL_CONNECTIONS is not None:
        connector_kwargs['limit'] = AIOHTTP_POOL_CONNECTIONS
    else:
        connector_kwargs['limit'] = 0  # aiohttp: 0 = unlimited
    if AIOHTTP_POOL_CONNECTIONS_PER_HOST is not None:
        connector_kwargs['limit_per_host'] = AIOHTTP_POOL_CONNECTIONS_PER_HOST
    else:
        connector_kwargs['limit_per_host'] = 0  # aiohttp: 0 = unlimited
    if settings.enabled:
        connector_kwargs['socket_factory'] = make_keepalive_socket_factory(settings)
        log.info('TCP keepalive enabled for shared aiohttp pool: %s', describe_settings(settings))
    return aiohttp.TCPConnector(**connector_kwargs)


async def get_session() -> aiohttp.ClientSession:
    """Return the shared aiohttp ClientSession, creating it lazily."""
    global _session
    if _session is None or _session.closed:
        connector = build_connector()
        timeout = get_client_timeout()
        _session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            trust_env=True,
        )
        log.info(
            'Created shared aiohttp session pool (limit=%s, per_host=%s, dns_ttl=%d, tcp_keepalive=%s)',
            AIOHTTP_POOL_CONNECTIONS or 'unlimited',
            AIOHTTP_POOL_CONNECTIONS_PER_HOST or 'unlimited',
            AIOHTTP_POOL_DNS_TTL,
            describe_settings(_KEEPALIVE_SETTINGS),
        )
    return _session


async def close_session():
    """Close the shared session.  Called during application shutdown."""
    global _session
    if _session and not _session.closed:
        await _session.close()
        log.info('Closed shared aiohttp session pool')
        _session = None


async def cleanup_response(
    response: Optional[aiohttp.ClientResponse],
    session: Optional[aiohttp.ClientSession] = None,
):
    """Release and close an aiohttp response, optionally closing the session.

    When using the shared pool, ``session`` should be ``None`` (the pool
    session is never closed per-request).  When a caller creates its own
    one-off session, pass it here to close it after the response.
    """
    if response:
        if not response.closed:
            # aiohttp 3.9+ made ClientResponse.close() synchronous (returns None).
            # Older versions returned a coroutine.  Handle both gracefully.
            result = response.close()
            if result is not None:
                await result
    if session:
        if not session.closed:
            result = session.close()
            if result is not None:
                await result


async def stream_wrapper(response, session=None, passthrough=False):
    """Wrap a stream to ensure cleanup happens even if streaming is interrupted.

    This is more reliable than BackgroundTask which may not run if the client
    disconnects.  When using the shared pool, ``session`` should be ``None``.

    ``passthrough=True`` yields raw network chunks (iter_any) instead of
    lines: byte-identical output without a buffer scan, slice and copy per
    line. Only for streams no internal consumer parses line-by-line.
    """
    try:
        if passthrough:
            stream = response.content.iter_any()
        else:
            stream = stream_chunks_handler(response.content)
        async for chunk in stream:
            yield chunk
    finally:
        await cleanup_response(response, session)
