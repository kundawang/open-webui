"""Tests for TCP keepalive support in the shared aiohttp connection pool.

Verification matrix requested for the feature:

* default-off behavior (no socket factory, kernel default SO_KEEPALIVE=0);
* enabling with validated probe parameters (options reach the real socket);
* illegal configuration values (warnings + safe defaults, connector still
  works against a local slow HTTP service);
* platform degradation (missing constants / failing setsockopt are diagnosed
  and skipped while the other options still apply);
* options are re-applied when a pooled connection is rebuilt;
* the shared ``session_pool.get_session()`` path wires the same factory.

The fake-socket tests exercise the option application logic directly; the
slow local ``aiohttp.web`` service tests verify what the kernel actually
accepts on live client sockets.  Tests are synchronous pytest functions that
run their async scenarios via ``asyncio.run`` so no pytest-asyncio mode is
required.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from typing import Any, Optional

import aiohttp
import pytest
from open_webui.utils import session_pool as sp
from open_webui.utils.tcp_keepalive import (
    DEFAULT_KEEPALIVE_COUNT,
    DEFAULT_KEEPALIVE_IDLE,
    DEFAULT_KEEPALIVE_INTERVAL,
    ENV_COUNT,
    ENV_ENABLED,
    ENV_IDLE,
    ENV_INTERVAL,
    KeepaliveSettings,
    apply_keepalive_to_socket,
    make_keepalive_socket_factory,
    parse_bool_env,
    parse_keepalive_settings,
    read_keepalive_options,
)

# A deliberately small probe schedule for live-socket tests: the values are
# valid (>= 1) and cheap; the probes themselves never fire during the short
# test window.
LIVE_SETTINGS = KeepaliveSettings(enabled=True, idle=5, interval=1, count=2)


class FakeSocket:
    """Socket double recording ``setsockopt`` calls and optionally failing."""

    def __init__(
        self,
        sock_type: int = socket.SOCK_STREAM,
        fail_optnames: Optional[set[int]] = None,
    ) -> None:
        self.type = sock_type
        self.calls: list[tuple[int, int, int]] = []
        self._fail_optnames = fail_optnames or set()
        self.closed = False

    def setsockopt(self, level: int, optname: int, value: int) -> None:
        self.calls.append((level, optname, value))
        if optname in self._fail_optnames:
            raise OSError(22, 'Invalid argument (fake)')

    def getsockopt(self, level: int, optname: int) -> int:
        for stored_level, stored_optname, value in reversed(self.calls):
            if stored_level == level and stored_optname == optname:
                return value
        return 0

    def close(self) -> None:
        self.closed = True


class FakeSocketModule:
    """``socket`` module stand-in exposing only the base socket constants."""

    SOL_SOCKET = 1
    SO_KEEPALIVE = 9
    IPPROTO_TCP = 6
    SOCK_STREAM = 1

    def __init__(self) -> None:
        self.created: list[FakeSocket] = []

    def socket(self, family: int = -1, type: int = -1, proto: int = -1) -> FakeSocket:
        sock = FakeSocket(sock_type=type)
        self.created.append(sock)
        return sock


class SlowResponseServer:
    """Local HTTP server that delays every response (simulates slow inference)."""

    def __init__(self, delay: float = 0.2) -> None:
        self.delay = delay
        self.runner: Any = None
        self.site: Any = None
        self.port = 0
        self.hit_count = 0

    async def __aenter__(self) -> 'SlowResponseServer':
        from aiohttp import web

        async def slow_handler(_request: 'web.Request') -> 'web.Response':
            self.hit_count += 1
            await asyncio.sleep(self.delay)
            return web.Response(text='slow-response-ok')

        app = web.Application()
        app.router.add_get('/slow', slow_handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await self.site.start()
        self.port = self.site._server.sockets[0].getsockname()[1]
        return self

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.port}/slow'

    async def __aexit__(self, *_exc: Any) -> None:
        if self.runner is not None:
            await self.runner.cleanup()


def _assert_live_options(sock: Any, settings: KeepaliveSettings) -> None:
    options = read_keepalive_options(sock)
    assert options['SO_KEEPALIVE'] == 1, options
    assert options['TCP_KEEPIDLE'] == settings.idle, options
    assert options['TCP_KEEPINTVL'] == settings.interval, options
    assert options['TCP_KEEPCNT'] == settings.count, options


def _pooled_protocols(connector: aiohttp.TCPConnector) -> list[Any]:
    protocols: list[Any] = []
    for conns in connector._conns.values():
        for proto, _timestamp in conns:
            protocols.append(proto)
    return protocols


def _pooled_socket(connector: aiohttp.TCPConnector) -> Any:
    """Return the raw socket of the connector's currently pooled connection.

    For a small fully-buffered response aiohttp may release the connection
    (and detach it from the response) before the response context is entered
    by the test; the pooled protocol is the stable handle to the live socket
    whose options we want to verify.
    """
    protocols = _pooled_protocols(connector)
    assert protocols, 'expected a pooled connection'
    transport = protocols[0].transport
    assert transport is not None
    return transport.get_extra_info('socket')


# ---------------------------------------------------------------------------
# Configuration parsing / validation
# ---------------------------------------------------------------------------


def test_default_config_is_disabled_with_tuned_defaults() -> None:
    settings = parse_keepalive_settings({})
    assert settings == KeepaliveSettings(
        enabled=False,
        idle=DEFAULT_KEEPALIVE_IDLE,
        interval=DEFAULT_KEEPALIVE_INTERVAL,
        count=DEFAULT_KEEPALIVE_COUNT,
    )
    assert KeepaliveSettings().enabled is False


@pytest.mark.parametrize('truthy', ['true', 'TRUE', '1', 'yes', 'on', ' True '])
def test_boolean_enable_accepts_common_truthy_values(truthy: str) -> None:
    settings = parse_keepalive_settings({ENV_ENABLED: truthy})
    assert settings.enabled is True


@pytest.mark.parametrize('falsy', ['false', 'FALSE', '0', 'no', 'off', ''])
def test_boolean_enable_accepts_common_falsy_values(falsy: str) -> None:
    assert parse_bool_env(falsy, ENV_ENABLED) is False
    assert parse_keepalive_settings({ENV_ENABLED: falsy}).enabled is False


def test_unrecognized_boolean_warns_and_defaults_off(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger='open_webui.utils.tcp_keepalive'):
        enabled = parse_bool_env('maybe', ENV_ENABLED)
    assert enabled is False
    assert any(ENV_ENABLED in record.message and 'maybe' in record.message for record in caplog.records)


def test_enabled_config_parses_explicit_probe_values() -> None:
    settings = parse_keepalive_settings(
        {
            ENV_ENABLED: 'true',
            ENV_IDLE: '30',
            ENV_INTERVAL: '5',
            ENV_COUNT: '2',
        }
    )
    assert settings.enabled is True
    assert (settings.idle, settings.interval, settings.count) == (30, 5, 2)


@pytest.mark.parametrize(
    ('key', 'bad_value'),
    [
        (ENV_IDLE, 'abc'),
        (ENV_IDLE, '-1'),
        (ENV_IDLE, '0'),
        (ENV_IDLE, '99999999'),
        (ENV_INTERVAL, 'not-a-number'),
        (ENV_INTERVAL, '-10'),
        (ENV_INTERVAL, '0'),
        (ENV_COUNT, 'xyz'),
        (ENV_COUNT, '-2'),
        (ENV_COUNT, '0'),
        (ENV_COUNT, '1000'),
    ],
)
def test_invalid_probe_values_fall_back_to_defaults_with_warning(
    caplog: pytest.LogCaptureFixture, key: str, bad_value: str
) -> None:
    env = {ENV_ENABLED: 'true', key: bad_value}
    with caplog.at_level(logging.WARNING, logger='open_webui.utils.tcp_keepalive'):
        settings = parse_keepalive_settings(env)
    assert settings.enabled is True
    if key == ENV_IDLE:
        assert settings.idle == DEFAULT_KEEPALIVE_IDLE
    elif key == ENV_INTERVAL:
        assert settings.interval == DEFAULT_KEEPALIVE_INTERVAL
    else:
        assert settings.count == DEFAULT_KEEPALIVE_COUNT
    assert any(key in record.message and bad_value in record.message for record in caplog.records), caplog.records


def test_empty_probe_values_use_defaults_without_warning() -> None:
    settings = parse_keepalive_settings(
        {ENV_ENABLED: 'true', ENV_IDLE: '', ENV_INTERVAL: '  ', ENV_COUNT: None}  # type: ignore[dict-item]
    )
    assert (settings.idle, settings.interval, settings.count) == (
        DEFAULT_KEEPALIVE_IDLE,
        DEFAULT_KEEPALIVE_INTERVAL,
        DEFAULT_KEEPALIVE_COUNT,
    )


# ---------------------------------------------------------------------------
# Fake-socket application
# ---------------------------------------------------------------------------


def test_disabled_settings_apply_no_options() -> None:
    sock = FakeSocket()
    results = apply_keepalive_to_socket(sock, KeepaliveSettings(enabled=False))
    assert results == []
    assert sock.calls == []


def test_enabled_settings_set_all_linux_options_on_fake_socket() -> None:
    sock = FakeSocket()
    settings = KeepaliveSettings(enabled=True, idle=42, interval=7, count=2)
    results = apply_keepalive_to_socket(sock, settings)
    statuses = {result.label: result.status for result in results}
    assert statuses == {
        'SO_KEEPALIVE': 'applied',
        'TCP_KEEPIDLE': 'applied',
        'TCP_KEEPINTVL': 'applied',
        'TCP_KEEPCNT': 'applied',
    }
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in sock.calls
    assert (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 42) in sock.calls
    assert (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 7) in sock.calls
    assert (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 2) in sock.calls


def test_unsupported_platform_constants_degrade_diagnosably(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_module = FakeSocketModule()
    sock = FakeSocket()
    with caplog.at_level(logging.WARNING, logger='open_webui.utils.tcp_keepalive'):
        results = apply_keepalive_to_socket(
            sock,
            LIVE_SETTINGS,
            socket_module=fake_module,
        )
    statuses = {result.label: result.status for result in results}
    assert statuses['SO_KEEPALIVE'] == 'applied'
    assert statuses['TCP_KEEPIDLE'] == 'unsupported'
    assert statuses['TCP_KEEPINTVL'] == 'unsupported'
    assert statuses['TCP_KEEPCNT'] == 'unsupported'
    # Only the universally-supported option reaches the socket.
    assert sock.calls == [(FakeSocketModule.SOL_SOCKET, FakeSocketModule.SO_KEEPALIVE, 1)]
    warning_text = '\n'.join(record.message for record in caplog.records)
    assert 'TCP_KEEPIDLE' in warning_text
    assert 'TCP_KEEPINTVL' in warning_text
    assert 'TCP_KEEPCNT' in warning_text


def test_setsockopt_failure_for_one_option_keeps_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sock = FakeSocket(fail_optnames={socket.TCP_KEEPIDLE})
    with caplog.at_level(logging.WARNING, logger='open_webui.utils.tcp_keepalive'):
        results = apply_keepalive_to_socket(sock, LIVE_SETTINGS)
    by_label = {result.label: result for result in results}
    assert by_label['TCP_KEEPIDLE'].status == 'failed'
    assert 'errno=22' in by_label['TCP_KEEPIDLE'].detail or 'OSError' in by_label['TCP_KEEPIDLE'].detail
    assert by_label['SO_KEEPALIVE'].status == 'applied'
    assert by_label['TCP_KEEPINTVL'].status == 'applied'
    assert by_label['TCP_KEEPCNT'].status == 'applied'
    # The failing call was attempted and the later options were still set.
    optnames_called = [optname for _level, optname, _value in sock.calls]
    assert socket.TCP_KEEPIDLE in optnames_called
    assert socket.TCP_KEEPINTVL in optnames_called
    assert socket.TCP_KEEPCNT in optnames_called
    assert any('TCP_KEEPIDLE' in record.message for record in caplog.records)


def test_non_stream_socket_skips_tcp_options() -> None:
    sock = FakeSocket(sock_type=socket.SOCK_DGRAM)
    results = apply_keepalive_to_socket(sock, LIVE_SETTINGS)
    statuses = {result.label: result.status for result in results}
    assert statuses['SO_KEEPALIVE'] == 'applied'
    assert statuses['TCP_KEEPIDLE'] == 'skipped'
    assert statuses['TCP_KEEPINTVL'] == 'skipped'
    assert statuses['TCP_KEEPCNT'] == 'skipped'
    assert all(
        optname not in (socket.TCP_KEEPIDLE, socket.TCP_KEEPINTVL, socket.TCP_KEEPCNT)
        for _level, optname, _value in sock.calls
    )


def test_factory_configures_every_socket_from_fake_module() -> None:
    fake_module = FakeSocketModule()
    factory = make_keepalive_socket_factory(LIVE_SETTINGS, socket_module=fake_module)
    addr_info = (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', 0))
    first = factory(addr_info)
    second = factory(addr_info)
    assert first is not second
    assert len(fake_module.created) == 2
    for fake_sock in fake_module.created:
        assert (FakeSocketModule.SOL_SOCKET, FakeSocketModule.SO_KEEPALIVE, 1) in fake_sock.calls


def test_factory_sets_options_on_real_socket() -> None:
    factory = make_keepalive_socket_factory(LIVE_SETTINGS)
    sock = factory((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', 0)))
    try:
        options = read_keepalive_options(sock)
        assert options['SO_KEEPALIVE'] == 1
        assert options['TCP_KEEPIDLE'] == LIVE_SETTINGS.idle
        assert options['TCP_KEEPINTVL'] == LIVE_SETTINGS.interval
        assert options['TCP_KEEPCNT'] == LIVE_SETTINGS.count
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# session_pool wiring
# ---------------------------------------------------------------------------


def test_env_module_exposes_validated_keepalive_constants() -> None:
    # The constants are parsed at import time from the process environment;
    # whatever the ambient env says, their types must be the documented ones
    # and the pool's captured settings must match them.
    assert isinstance(sp.AIOHTTP_POOL_TCP_KEEPALIVE, bool)
    assert isinstance(sp.AIOHTTP_POOL_KEEPALIVE_IDLE, int)
    assert isinstance(sp.AIOHTTP_POOL_KEEPALIVE_INTERVAL, int)
    assert isinstance(sp.AIOHTTP_POOL_KEEPALIVE_COUNT, int)
    assert sp._KEEPALIVE_SETTINGS == KeepaliveSettings(
        enabled=sp.AIOHTTP_POOL_TCP_KEEPALIVE,
        idle=sp.AIOHTTP_POOL_KEEPALIVE_IDLE,
        interval=sp.AIOHTTP_POOL_KEEPALIVE_INTERVAL,
        count=sp.AIOHTTP_POOL_KEEPALIVE_COUNT,
    )


def test_build_connector_default_disabled_has_no_factory() -> None:
    async def scenario() -> None:
        connector = sp.build_connector(KeepaliveSettings(enabled=False))
        try:
            assert connector._socket_factory is None
        finally:
            await connector.close()

    asyncio.run(scenario())


def test_build_connector_preserves_existing_pool_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sp, 'AIOHTTP_POOL_CONNECTIONS', 42)
    monkeypatch.setattr(sp, 'AIOHTTP_POOL_CONNECTIONS_PER_HOST', 7)

    async def scenario() -> None:
        connector = sp.build_connector(KeepaliveSettings(enabled=False))
        try:
            assert connector.limit == 42
            assert connector.limit_per_host == 7
            assert connector._socket_factory is None
        finally:
            await connector.close()

    asyncio.run(scenario())


def test_build_connector_enabled_installs_working_factory() -> None:
    async def scenario() -> None:
        connector = sp.build_connector(LIVE_SETTINGS)
        try:
            assert connector._socket_factory is not None
            sock = connector._socket_factory(
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', 0))
            )
            try:
                _assert_live_options(sock, LIVE_SETTINGS)
            finally:
                sock.close()
        finally:
            await connector.close()

    asyncio.run(scenario())


def test_shared_get_session_wires_keepalive_factory(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(sp, '_KEEPALIVE_SETTINGS', LIVE_SETTINGS)
    monkeypatch.setattr(sp, '_session', None)

    async def scenario() -> None:
        with caplog.at_level(logging.INFO, logger='open_webui.utils.session_pool'):
            session = await sp.get_session()
            try:
                assert session.connector._socket_factory is not None
            finally:
                await sp.close_session()
        assert sp._session is None
        assert any('TCP keepalive enabled' in record.message for record in caplog.records)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# End-to-end against a local slow HTTP service
# ---------------------------------------------------------------------------


def test_local_slow_server_disabled_leaves_kernel_defaults() -> None:
    settings = KeepaliveSettings(enabled=False)

    async def scenario() -> None:
        async with SlowResponseServer(delay=0.15) as server:
            connector = sp.build_connector(settings)
            try:
                assert connector._socket_factory is None
                timeout = aiohttp.ClientTimeout(total=15)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    async with session.get(server.url) as response:
                        assert response.status == 200
                        assert await response.text() == 'slow-response-ok'
                    options = read_keepalive_options(_pooled_socket(connector))
                    assert options['SO_KEEPALIVE'] == 0
            finally:
                await connector.close()

    asyncio.run(scenario())


def test_local_slow_server_enabled_sets_options_and_reapplies_on_rebuild() -> None:
    settings = LIVE_SETTINGS

    async def scenario() -> None:
        async with SlowResponseServer(delay=0.2) as server:
            connector = sp.build_connector(settings)
            created_sockets: list[Any] = []
            inner_factory = connector._socket_factory

            def counting_factory(addr_info: tuple[Any, ...]) -> Any:
                sock = inner_factory(addr_info)
                created_sockets.append(sock)
                return sock

            connector._socket_factory = counting_factory
            try:
                timeout = aiohttp.ClientTimeout(total=15)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    # First request over a freshly created pooled connection.
                    async with session.get(server.url) as response:
                        assert response.status == 200
                        assert await response.text() == 'slow-response-ok'
                    assert len(created_sockets) == 1
                    sock1 = _pooled_socket(connector)
                    _assert_live_options(sock1, settings)

                    # Simulate the flow being torn down (firewall/reset/process
                    # restart of the peer path): close the pooled transport.
                    protocols = _pooled_protocols(connector)
                    assert len(protocols) == 1
                    protocols[0].transport.close()
                    await asyncio.sleep(0.1)

                    # Second request must rebuild the connection and the new
                    # socket must carry the same keepalive options.
                    async with session.get(server.url) as response:
                        assert response.status == 200
                        assert await response.text() == 'slow-response-ok'
                    assert len(created_sockets) == 2
                    sock2 = _pooled_socket(connector)
                    _assert_live_options(sock2, settings)
                    assert sock2 is not sock1
            finally:
                await connector.close()

    asyncio.run(scenario())


def test_invalid_config_values_fallback_then_work_against_slow_server(
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = {
        ENV_ENABLED: 'true',
        ENV_IDLE: 'bogus',
        ENV_INTERVAL: '-7',
        ENV_COUNT: '100000',
    }
    with caplog.at_level(logging.WARNING, logger='open_webui.utils.tcp_keepalive'):
        settings = parse_keepalive_settings(env)
    assert settings == KeepaliveSettings(
        enabled=True,
        idle=DEFAULT_KEEPALIVE_IDLE,
        interval=DEFAULT_KEEPALIVE_INTERVAL,
        count=DEFAULT_KEEPALIVE_COUNT,
    )
    assert len(caplog.records) >= 3

    async def scenario() -> None:
        async with SlowResponseServer(delay=0.15) as server:
            connector = sp.build_connector(settings)
            try:
                timeout = aiohttp.ClientTimeout(total=15)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    async with session.get(server.url) as response:
                        assert response.status == 200
                        assert await response.text() == 'slow-response-ok'
                    _assert_live_options(_pooled_socket(connector), settings)
            finally:
                await connector.close()

    asyncio.run(scenario())


def test_shared_get_session_serves_slow_server_with_keepalive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sp, '_KEEPALIVE_SETTINGS', LIVE_SETTINGS)
    monkeypatch.setattr(sp, '_session', None)
    # The shared session uses trust_env=True; force local requests past any
    # ambient proxy configuration in the test environment.
    monkeypatch.setenv('NO_PROXY', '*')
    monkeypatch.setenv('no_proxy', '*')

    async def scenario() -> None:
        async with SlowResponseServer(delay=0.15) as server:
            session = await sp.get_session()
            try:
                # trust_env is unchanged from the pool's original design.
                assert session._trust_env is True
                async with session.get(server.url) as response:
                    assert response.status == 200
                    assert await response.text() == 'slow-response-ok'
                _assert_live_options(_pooled_socket(session.connector), LIVE_SETTINGS)
            finally:
                await sp.close_session()

    asyncio.run(scenario())
