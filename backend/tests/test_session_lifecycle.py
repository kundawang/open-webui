"""Integration tests for browser session idle timeout and absolute lifetime.

Exercises the real router stack (signin → get_current_user → renew → signout)
against file-backed SQLite with the controllable clock, so boundary moments are
deterministic without real sleeps. The frozen_clock fixture pins time at BASE
for the entire test, including time spent inside ASGI requests.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from open_webui.models.auth_sessions import AuthSessions
from open_webui.models.auths import Auths
from open_webui.models.config import Config
from open_webui.routers import auths as auths_router
from open_webui.utils.auth import create_token, decode_token, get_current_user, get_human_user, is_valid_token

BASE = 1_800_000_000
IDLE_POLICY = {'auth.session_idle_timeout': '30m', 'auth.session_absolute_timeout': '8h'}


def _build_app() -> FastAPI:
    app = FastAPI()
    app.state.redis = None
    app.include_router(auths_router.router, prefix='/api/v1/auths')

    @app.get('/api/v1/whoami')
    async def whoami(user=Depends(get_current_user)):
        return {'id': user.id, 'email': user.email}

    @app.get('/api/v1/human')
    async def human(user=Depends(get_human_user)):
        return {'id': user.id}

    return app


@pytest.fixture
async def client():
    app = _build_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test', follow_redirects=True) as ac:
        yield ac


async def _make_user(email='alice@example.com', password='correct horse battery staple'):
    from open_webui.utils.auth import get_password_hash

    user = await Auths.insert_new_auth(
        email=email,
        password=await get_password_hash(password),
        name='Alice',
        role='admin',
    )
    return user, password


async def _signin(client: AsyncClient, email='alice@example.com', password='correct horse battery staple'):
    response = await client.post('/api/v1/auths/signin', json={'email': email, 'password': password})
    assert response.status_code == 200, response.text
    return response.json()


async def _configure(policy: dict):
    await Config.upsert(
        {
            'auth.jwt_expiry': '15m',
            'auth.mfa.enable': False,
            **policy,
        }
    )


async def test_login_creates_session_row_with_both_deadlines(frozen_clock, client):
    await _configure(IDLE_POLICY)
    user, password = await _make_user()

    payload = await _signin(client, password=password)
    claims = decode_token(payload['token'])
    assert claims['sid_kind'] == 'web'
    assert claims['auth_time'] == BASE
    assert claims['exp'] == BASE + 15 * 60  # jwt_expiry is the nearest bound here

    assert len(await AuthSessions.list(user.id)) == 1
    row = await AuthSessions.get(claims['sid'])
    assert row.absolute_expires_at == BASE + 8 * 3_600
    assert row.expires_at == BASE + 30 * 60  # idle deadline


async def test_activity_extends_idle_but_requests_keep_working(frozen_clock, client):
    # JWT outlives the idle window here so the request reaches the session check;
    # short-JWT behavior is covered separately by the renewal tests.
    await _configure(IDLE_POLICY)
    await Config.upsert({'auth.jwt_expiry': '8h'})
    _, password = await _make_user()

    session = await _signin(client, password=password)
    token = session['token']
    sid = decode_token(token)['sid']

    # 20 minutes of activity: below the 30-minute idle window, so the
    # session survives and each request slides the idle deadline.
    frozen_clock.advance(20 * 60)
    response = await client.get('/api/v1/whoami', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == 200
    row = await AuthSessions.get(sid)
    assert row.expires_at == BASE + 20 * 60 + 30 * 60
    assert row.absolute_expires_at == BASE + 8 * 3_600


async def test_idle_expiry_rejects_token_and_blocks_renewal(frozen_clock, client):
    await _configure(IDLE_POLICY)
    await Config.upsert({'auth.jwt_expiry': '8h'})
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']

    # Silent for 31 minutes — past the idle deadline.
    frozen_clock.advance(31 * 60)
    response = await client.get('/api/v1/whoami', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == 401

    # The expired token must not be silently refreshable.
    renew = await client.post('/api/v1/auths/renew', headers={'Authorization': f'Bearer {token}'})
    assert renew.status_code == 401


async def test_absolute_ceiling_cuts_off_busy_session(frozen_clock, client):
    # JWT lifetime matches the idle window; an active client renews every 15m.
    await _configure(IDLE_POLICY)
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    sid = decode_token(token)['sid']
    auth_time = decode_token(token)['auth_time']

    # Simulate an always-busy browser: activity every 15 minutes, with token
    # renewal whenever the JWT nears expiry, across the whole 8-hour window.
    for quarter_hours in range(1, 33):  # 15m ... 8h
        frozen_clock.advance(15 * 60)
        headers = {'Authorization': f'Bearer {token}'}
        whoami = await client.get('/api/v1/whoami', headers=headers)
        renew = await client.post('/api/v1/auths/renew', headers=headers)
        if quarter_hours < 32:
            assert whoami.status_code == 200, (quarter_hours, whoami.text)
            assert renew.status_code == 200, (quarter_hours, renew.text)
            token = renew.json()['token']
            # Every rotation preserves the first-authentication time.
            assert decode_token(token)['auth_time'] == auth_time
            assert decode_token(token)['sid'] == sid

    # At the 8-hour absolute ceiling renewal and access both fail.
    assert whoami.status_code == 401
    assert renew.status_code == 401
    row = await AuthSessions.get(sid)
    assert row.absolute_expires_at <= frozen_clock.now_int()


async def test_renew_preserves_auth_time_and_rotates_token(frozen_clock, client):
    await _configure(IDLE_POLICY)
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    original_claims = decode_token(token)

    # 10 minutes later, before JWT expiry, the client renews.
    frozen_clock.advance(10 * 60)
    renew = await client.post('/api/v1/auths/renew', headers={'Authorization': f'Bearer {token}'})
    assert renew.status_code == 200
    renewed = renew.json()
    new_claims = decode_token(renewed['token'])

    # First authentication time is preserved — renewal is not a re-login.
    assert new_claims['auth_time'] == original_claims['auth_time'] == BASE
    assert new_claims['sid'] == original_claims['sid']
    assert new_claims['jti'] != original_claims['jti']
    # Access token lifetime is the nearest bound: jwt_expiry (15m) < idle (30m).
    assert renewed['expires_at'] == BASE + 10 * 60 + 15 * 60


async def test_renew_near_absolute_ceiling_shrinks_token_lifetime(frozen_clock, client):
    # Long JWT so requests reach the renew endpoint; the absolute ceiling must
    # still clamp the replacement token's lifetime even on an active session.
    await _configure(IDLE_POLICY)
    await Config.upsert({'auth.jwt_expiry': '24h'})
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']

    # Stay active within the 30-minute idle window until one minute before the
    # ceiling, rotating the access token on every step like a real browser.
    for _ in range(18):  # 18 x 25m = 7h30m, each ping safely inside idle window
        frozen_clock.advance(25 * 60)
        headers = {'Authorization': f'Bearer {token}'}
        ping = await client.get('/api/v1/whoami', headers=headers)
        assert ping.status_code == 200
        rotated = await client.post('/api/v1/auths/renew', headers=headers)
        assert rotated.status_code == 200
        token = rotated.json()['token']

    # 7h30m elapsed; move to one minute before the 8-hour ceiling.
    headers = {'Authorization': f'Bearer {token}'}
    frozen_clock.advance(30 * 60 - 60)
    renew = await client.post('/api/v1/auths/renew', headers=headers)
    assert renew.status_code == 200
    assert renew.json()['expires_at'] == BASE + 8 * 3_600

    # The clamped token lives exactly 60 seconds and then dies at the ceiling.
    frozen_clock.advance(60)
    last = await client.get(
        '/api/v1/whoami', headers={'Authorization': f"Bearer {renew.json()['token']}"}
    )
    assert last.status_code == 401


async def test_legacy_config_keeps_single_jwt_without_session_row(frozen_clock, client):
    # Both limits unset: historical behavior — no auth_session row, no sid claim.
    await _configure({'auth.session_idle_timeout': '', 'auth.session_absolute_timeout': ''})
    user, password = await _make_user()

    payload = await _signin(client, password=password)
    claims = decode_token(payload['token'])
    assert 'sid' not in claims
    assert claims['exp'] == BASE + 15 * 60
    assert await AuthSessions.list(user.id) == []

    # The token still authenticates normally.
    frozen_clock.advance(100)
    response = await client.get(
        '/api/v1/whoami', headers={'Authorization': f"Bearer {payload['token']}"}
    )
    assert response.status_code == 200

    # Renewal is refused for legacy sessions rather than silently minting tokens.
    renew = await client.post(
        '/api/v1/auths/renew', headers={'Authorization': f"Bearer {payload['token']}"}
    )
    assert renew.status_code == 401


async def test_signout_revokes_session_row(frozen_clock, client):
    await _configure(IDLE_POLICY)
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    sid = decode_token(token)['sid']
    assert await AuthSessions.get(sid) is not None

    response = await client.post('/api/v1/auths/signout', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == 200
    assert await AuthSessions.get(sid) is None

    # The token no longer validates.
    assert await is_valid_token(decode_token(token)) is False


async def test_concurrent_requests_all_validate_but_idle_slides_once(frozen_clock, client):
    await _configure(IDLE_POLICY)
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    headers = {'Authorization': f'Bearer {token}'}
    frozen_clock.advance(60)

    # Fan out concurrent requests; none may fail and the idle deadline is
    # allowed to converge on a single value (no lost/duplicate-row errors).
    results = await asyncio.gather(*[client.get('/api/v1/whoami', headers=headers) for _ in range(10)])
    assert all(response.status_code == 200 for response in results)

    sid = decode_token(token)['sid']
    row = await AuthSessions.get(sid)
    assert row.expires_at == BASE + 60 + 30 * 60
    assert row.absolute_expires_at == BASE + 8 * 3_600


async def test_stamp_revocation_invalidates_web_session(frozen_clock, client):
    await _configure(IDLE_POLICY)
    user, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    assert await is_valid_token(decode_token(token)) is True

    # Rotating the account session stamp (e.g. password change) must kill
    # the browser session even while its deadlines are still far away.
    from open_webui.internal.db import get_async_db

    async with get_async_db() as db:
        await Auths.revoke_sessions_by_user_id(user.id, db=db)
        await db.commit()

    assert await is_valid_token(decode_token(token)) is False


async def test_expired_jwt_cannot_reach_renewal_even_if_session_alive(frozen_clock, client):
    # Short JWT (1m) with long idle window: JWT exp must block renewal outright.
    await _configure(IDLE_POLICY)
    await Config.upsert({'auth.jwt_expiry': '1m'})
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    frozen_clock.advance(61)  # JWT expired, session row still valid

    renew = await client.post('/api/v1/auths/renew', headers={'Authorization': f'Bearer {token}'})
    assert renew.status_code == 401
    whoami = await client.get('/api/v1/whoami', headers={'Authorization': f'Bearer {token}'})
    assert whoami.status_code == 401


async def test_background_slide_failure_does_not_block_request(frozen_clock, monkeypatch, client):
    await _configure(IDLE_POLICY)
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']

    async def _boom(*args, **kwargs):
        raise RuntimeError('database unavailable')

    import open_webui.models.auth_sessions as auth_sessions_module

    monkeypatch.setattr(auth_sessions_module.AuthSessions, 'slide_idle', _boom)

    response = await client.get('/api/v1/whoami', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == 200


async def test_native_tokens_without_sid_are_not_treated_as_web_sessions(frozen_clock, client):
    # A token without sid_kind=web must never trigger idle sliding.
    await _configure(IDLE_POLICY)
    user, _ = await _make_user()
    auth = await Auths.get_auth_by_id(user.id)

    native_token = create_token(
        {'id': user.id, 'typ': 'session', 'session_stamp': auth.session_stamp, 'auth_method': 'password'}
    )
    # No auth_session row exists, yet the legacy token validates.
    assert await is_valid_token(decode_token(native_token)) is True
    response = await client.get('/api/v1/human', headers={'Authorization': f'Bearer {native_token}'})
    assert response.status_code == 200


async def test_boundary_exactly_at_idle_deadline_is_expired(frozen_clock, client):
    await _configure(IDLE_POLICY)
    await Config.upsert({'auth.jwt_expiry': '8h'})
    _, password = await _make_user()

    token = (await _signin(client, password=password))['token']
    # Advance precisely to the idle deadline: the <= comparison must reject it.
    frozen_clock.advance(30 * 60)
    response = await client.get('/api/v1/whoami', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == 401



async def test_oauth_source_login_uses_policy_session(frozen_clock, client):
    # OAuth/LDAP/other sources all funnel through create_session_response, so
    # they must get the same idle/absolute treatment with their auth_method.
    await _configure(IDLE_POLICY)
    user, _ = await _make_user(email='oauth@example.com')
    auth = await Auths.get_auth_by_id(user.id)

    class _Req:
        class state:
            user = None

        app = None

    from open_webui.utils.auth import create_session_response

    result = await create_session_response(
        _Req(), user, response=None, set_cookie=False, source='oauth', auth=auth
    )
    claims = decode_token(result['token'])
    assert claims['auth_method'] == 'oauth'
    assert claims['sid_kind'] == 'web'
    assert claims['auth_time'] == BASE

    row = await AuthSessions.get(claims['sid'])
    assert row.absolute_expires_at == BASE + 8 * 3_600
    assert row.expires_at == BASE + 30 * 60
