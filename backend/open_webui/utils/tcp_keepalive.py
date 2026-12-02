"""Platform-aware TCP keepalive for the shared aiohttp connection pool.

Why this exists
---------------
Remote inference requests can stay unanswered for a long time while a model
generates.  The TCP connection carries no traffic during that wait, and
stateful firewalls / NAT gateways along the path often reap idle flows after
a few minutes.  The operating system's default keepalive timer (Linux:
``tcp_keepalive_time = 7200`` seconds) only starts probing two hours later --
far too late.  When the firewall has already dropped the flow, the request
fails with a reset or a read timeout, and raising the HTTP timeout does not
help because no response is ever coming through the dead connection.

Enabling TCP keepalive makes the kernel emit probe segments early enough to
refresh the firewall/NAT state.  This module is the single place where the
feature is configured and applied:

* :func:`parse_keepalive_settings` validates the environment configuration
  (enable switch plus idle / interval / probe-count parameters) and falls
  back to tuned defaults with a warning for illegal values;
* :func:`build_option_specs` maps the parameters to the socket options the
  *current platform* actually exposes (Linux ``TCP_KEEPIDLE`` /
  ``TCP_KEEPINTVL`` / ``TCP_KEEPCNT``; macOS/BSD ``TCP_KEEPALIVE`` for the
  idle knob; Windows/Python builds may only expose ``SO_KEEPALIVE``);
* :func:`make_keepalive_socket_factory` produces the ``socket_factory``
  consumed by ``aiohttp.TCPConnector`` (via aiohappyeyeballs).  The factory
  runs for **every** new socket, so connections rebuilt after eviction or
  failure receive the same options;
* unsupported constants and ``setsockopt`` failures are logged and reported
  as degraded results instead of breaking connectivity.

The feature is opt-in and **off by default**.  It only tunes raw TCP
socket options; it does not touch TLS context, proxy handling, retries or
any HTTP timeout.
"""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

log = logging.getLogger(__name__)

# Environment variable names (kept next to the other AIOHTTP_POOL_* knobs).
ENV_ENABLED = 'AIOHTTP_POOL_TCP_KEEPALIVE'
ENV_IDLE = 'AIOHTTP_POOL_KEEPALIVE_IDLE'
ENV_INTERVAL = 'AIOHTTP_POOL_KEEPALIVE_INTERVAL'
ENV_COUNT = 'AIOHTTP_POOL_KEEPALIVE_COUNT'

# Tuned probe timing.  The idle delay is well below the typical 300-900s
# firewall/NAT idle timeout; interval/count keep failed-connection detection
# under a minute once probes start.  Probe traffic itself is negligible.
DEFAULT_KEEPALIVE_IDLE = 60  # seconds a connection may be idle before probes
DEFAULT_KEEPALIVE_INTERVAL = 10  # seconds between keepalive probes
DEFAULT_KEEPALIVE_COUNT = 3  # unanswered probes before the kernel gives up

# Sanity bounds.  Values outside these ranges are almost always configuration
# mistakes (negative numbers, unit confusion such as milliseconds, typos).
IDLE_RANGE = (1, 24 * 60 * 60)  # 1 second .. 24 hours
INTERVAL_RANGE = (1, 60 * 60)  # 1 second .. 1 hour
COUNT_RANGE = (1, 100)

_TRUE_VALUES = frozenset({'1', 'true', 'yes', 'on'})
_FALSE_VALUES = frozenset({'0', 'false', 'no', 'off', ''})

# Result statuses reported by :func:`apply_keepalive_to_socket`.
STATUS_APPLIED = 'applied'
STATUS_UNSUPPORTED = 'unsupported'
STATUS_FAILED = 'failed'
STATUS_SKIPPED = 'skipped'


@dataclass(frozen=True)
class KeepaliveSettings:
    """Validated TCP keepalive configuration.

    When ``enabled`` is false the connector must not install a socket
    factory and sockets keep the platform/aiohttp defaults.  The probe
    fields are always concrete in-range integers: invalid environment
    values are replaced by the tuned defaults during parsing.
    """

    enabled: bool = False
    idle: int = DEFAULT_KEEPALIVE_IDLE
    interval: int = DEFAULT_KEEPALIVE_INTERVAL
    count: int = DEFAULT_KEEPALIVE_COUNT


@dataclass(frozen=True)
class OptionResult:
    """Outcome of applying one socket option."""

    label: str
    status: str
    detail: str = ''


@dataclass(frozen=True)
class SocketOptionSpec:
    """One socket option to set, with ``optname=None`` meaning unavailable."""

    label: str
    level: int
    optname: Optional[int]
    value: int
    tcp_only: bool = False


def parse_bool_env(raw: Optional[str], var_name: str, default: bool = False) -> bool:
    """Parse a boolean environment value.

    Recognizes ``true/1/yes/on`` (case-insensitive) as true and
    ``false/0/no/off`` as false.  Unrecognized non-empty values produce a
    warning and resolve to ``default`` so a typo is diagnosable rather than
    silently flipping the feature.
    """
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    log.warning(
        '%s=%r is not a recognized boolean (expected true/false, 1/0, yes/no or on/off); TCP keepalive enabled=%s',
        var_name,
        raw,
        default,
    )
    return default


def parse_probe_int(
    raw: Optional[str],
    var_name: str,
    default: int,
    value_range: tuple[int, int],
) -> int:
    """Validate a probe parameter as an in-range positive integer.

    Empty/unset → ``default``.  Non-integer or out-of-range values are
    logged (with the variable name and bad value) and replaced by
    ``default``, matching the defensive parsing style of the other
    ``AIOHTTP_*`` settings.
    """
    if raw is None or str(raw).strip() == '':
        return default
    try:
        value = int(str(raw).strip())
    except (ValueError, TypeError):
        log.warning(
            '%s=%r is not an integer; using default %s',
            var_name,
            raw,
            default,
        )
        return default
    minimum, maximum = value_range
    if value < minimum or value > maximum:
        log.warning(
            '%s=%s is outside the supported range [%s, %s]; using default %s',
            var_name,
            value,
            minimum,
            maximum,
            default,
        )
        return default
    return value


def parse_keepalive_settings(env: Optional[Mapping[str, str]] = None) -> KeepaliveSettings:
    """Parse and validate the keepalive configuration from an environment mapping.

    ``env`` defaults to :data:`os.environ`; passing a mapping makes the
    parser trivially testable without touching process environment.
    """
    if env is None:
        env = os.environ
    enabled = parse_bool_env(env.get(ENV_ENABLED), ENV_ENABLED, default=False)
    idle = parse_probe_int(env.get(ENV_IDLE), ENV_IDLE, DEFAULT_KEEPALIVE_IDLE, IDLE_RANGE)
    interval = parse_probe_int(
        env.get(ENV_INTERVAL),
        ENV_INTERVAL,
        DEFAULT_KEEPALIVE_INTERVAL,
        INTERVAL_RANGE,
    )
    count = parse_probe_int(env.get(ENV_COUNT), ENV_COUNT, DEFAULT_KEEPALIVE_COUNT, COUNT_RANGE)
    return KeepaliveSettings(enabled=enabled, idle=idle, interval=interval, count=count)


def _constant(socket_module: Any, *names: str) -> Optional[int]:
    """Return the first defined socket constant among ``names``."""
    for name in names:
        value = getattr(socket_module, name, None)
        if isinstance(value, int):
            return value
    return None


def build_option_specs(
    settings: KeepaliveSettings,
    socket_module: Any = socket,
) -> list[SocketOptionSpec]:
    """Build the platform-specific option list for ``settings``.

    Constants missing from ``socket_module`` (e.g. ``TCP_KEEPIDLE`` on a
    platform/Python build that does not expose it) yield a spec with
    ``optname=None``; :func:`apply_keepalive_to_socket` turns that into a
    diagnostic skip.
    """
    tcp_level = getattr(socket_module, 'IPPROTO_TCP', socket.IPPROTO_TCP)
    specs = [
        SocketOptionSpec(
            label='SO_KEEPALIVE',
            level=getattr(socket_module, 'SOL_SOCKET', socket.SOL_SOCKET),
            optname=getattr(socket_module, 'SO_KEEPALIVE', None),
            value=1,
        ),
    ]
    # Idle time before the first probe.  Linux and most POSIX systems expose
    # TCP_KEEPIDLE; macOS/BSD name the same knob TCP_KEEPALIVE.  Never use a
    # name that is merely a different option on the running platform: the
    # fallback list is ordered and only the first *defined* constant wins.
    idle_optname = _constant(socket_module, 'TCP_KEEPIDLE', 'TCP_KEEPALIVE')
    specs.append(
        SocketOptionSpec(
            label='TCP_KEEPIDLE',
            level=tcp_level,
            optname=idle_optname,
            value=settings.idle,
            tcp_only=True,
        )
    )
    specs.append(
        SocketOptionSpec(
            label='TCP_KEEPINTVL',
            level=tcp_level,
            optname=_constant(socket_module, 'TCP_KEEPINTVL'),
            value=settings.interval,
            tcp_only=True,
        )
    )
    specs.append(
        SocketOptionSpec(
            label='TCP_KEEPCNT',
            level=tcp_level,
            optname=_constant(socket_module, 'TCP_KEEPCNT'),
            value=settings.count,
            tcp_only=True,
        )
    )
    return specs


def apply_keepalive_to_socket(
    sock: Any,
    settings: KeepaliveSettings,
    *,
    socket_module: Any = socket,
    logger: logging.Logger = log,
) -> list[OptionResult]:
    """Apply keepalive options to a socket-like object.

    Every option is attempted independently.  Missing platform constants
    and ``setsockopt`` failures are logged at warning level and returned as
    :class:`OptionResult` entries; this function never raises for a
    keepalive-specific problem so that connectivity is never impaired by
    the enhancement itself.
    """
    results: list[OptionResult] = []
    if not settings.enabled:
        return results

    sock_type = getattr(sock, 'type', None)
    stream_type = getattr(socket_module, 'SOCK_STREAM', socket.SOCK_STREAM)

    for spec in build_option_specs(settings, socket_module):
        if spec.tcp_only and sock_type is not None and sock_type != stream_type:
            results.append(OptionResult(spec.label, STATUS_SKIPPED, f'not a SOCK_STREAM socket (type={sock_type})'))
            continue
        if spec.optname is None:
            logger.warning(
                'TCP keepalive option %s is not exposed by this platform/Python build; '
                'skipping it. SO_KEEPALIVE and any supported probe options are still applied.',
                spec.label,
            )
            results.append(OptionResult(spec.label, STATUS_UNSUPPORTED, 'socket constant not defined'))
            continue
        try:
            sock.setsockopt(spec.level, spec.optname, spec.value)
        except OSError as exc:
            logger.warning(
                'Failed to set TCP keepalive %s=%s (level=%s, optname=%s) on socket %r: '
                '%s [errno=%s]; continuing with the remaining options.',
                spec.label,
                spec.value,
                spec.level,
                spec.optname,
                sock,
                exc,
                exc.errno,
            )
            results.append(OptionResult(spec.label, STATUS_FAILED, f'{type(exc).__name__}: {exc}'))
        else:
            logger.debug('Applied TCP keepalive %s=%s', spec.label, spec.value)
            results.append(OptionResult(spec.label, STATUS_APPLIED))
    return results


def make_keepalive_socket_factory(
    settings: KeepaliveSettings,
    *,
    socket_module: Any = socket,
    logger: logging.Logger = log,
) -> Any:
    """Create an aiohttp/aiohappyeyeballs-compatible socket factory.

    The callable receives an ``AddrInfoType`` tuple
    ``(family, type, proto, canonname, sockaddr)`` and must return a
    connected-ready :class:`socket.socket` (aiohappyeyeballs sets it
    non-blocking and connects).  Keepalive options are applied to the brand
    new socket before connection; because the factory is invoked per
    connection attempt, every rebuilt pool connection is configured.
    """

    def socket_factory(addr_info: tuple[Any, ...]) -> Any:
        family, sock_type, proto = addr_info[0], addr_info[1], addr_info[2]
        sock = socket_module.socket(family=family, type=sock_type, proto=proto)
        try:
            apply_keepalive_to_socket(
                sock,
                settings,
                socket_module=socket_module,
                logger=logger,
            )
        except Exception:  # noqa: BLE001 - keep outbound connectivity working
            logger.warning(
                'Unexpected error while applying TCP keepalive to a new socket; '
                'the connection proceeds without keepalive.',
                exc_info=True,
            )
        return sock

    return socket_factory


def read_keepalive_options(sock: Any, *, socket_module: Any = socket) -> dict[str, Any]:
    """Read back the keepalive options of a live socket (diagnostics/tests).

    Returns a mapping of option label to current value.  Options the
    platform does not expose or that cannot be read are omitted; callers
    can compare this against :class:`KeepaliveSettings` to verify what the
    kernel actually accepted.
    """
    values: dict[str, Any] = {}
    for spec in build_option_specs(KeepaliveSettings(enabled=True), socket_module):
        if spec.optname is None:
            continue
        try:
            values[spec.label] = sock.getsockopt(spec.level, spec.optname)
        except OSError:
            continue
    return values


def describe_settings(settings: KeepaliveSettings) -> str:
    """Return a one-line human-readable summary for startup logs."""
    if not settings.enabled:
        return 'disabled (AIOHTTP_POOL_TCP_KEEPALIVE is not true)'
    return f'enabled (idle={settings.idle}s, interval={settings.interval}s, count={settings.count})'
