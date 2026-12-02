"""Admin API validation for the session timeout configuration."""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from open_webui.models.auths import Auths
from open_webui.models.config import Config
from open_webui.routers import auths as auths_router


def _build_app() -> FastAPI:
    app = FastAPI()
    app.state.redis = None
    app.include_router(auths_router.router, prefix='/api/v1/auths')
    return app


@pytest.fixture
async def admin_client():
    app = _build_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        from open_webui.utils.auth import get_password_hash

        await Auths.insert_new_auth(
            email='root@example.com',
            password=await get_password_hash('admin password'),
            name='Root',
            role='admin',
        )
        login = await ac.post(
            '/api/v1/auths/signin', json={'email': 'root@example.com', 'password': 'admin password'}
        )
        assert login.status_code == 200, login.text
        ac.headers.update({'Authorization': f"Bearer {login.json()['token']}"})
        yield ac


async def _current_form(client: AsyncClient) -> dict:
    response = await client.get('/api/v1/auths/admin/config')
    assert response.status_code == 200, response.text
    return response.json()


async def test_admin_persists_idle_and_absolute_timeouts(frozen_clock, admin_client):
    await Config.upsert({'auth.session_idle_timeout': '', 'auth.session_absolute_timeout': ''})
    form = await _current_form(admin_client)
    form.update({'SESSION_IDLE_TIMEOUT': '30m', 'SESSION_ABSOLUTE_TIMEOUT': '8h'})

    response = await admin_client.post('/api/v1/auths/admin/config', json=form)
    assert response.status_code == 200, response.text
    assert response.json()['SESSION_IDLE_TIMEOUT'] == '30m'
    assert response.json()['SESSION_ABSOLUTE_TIMEOUT'] == '8h'
    assert await Config.get('auth.session_idle_timeout') == '30m'
    assert await Config.get('auth.session_absolute_timeout') == '8h'


async def test_admin_rejects_malformed_duration(frozen_clock, admin_client):
    form = await _current_form(admin_client)
    form.update({'SESSION_IDLE_TIMEOUT': 'soon', 'SESSION_ABSOLUTE_TIMEOUT': '8h'})

    response = await admin_client.post('/api/v1/auths/admin/config', json=form)
    assert response.status_code == 400


async def test_admin_rejects_absolute_shorter_than_idle(frozen_clock, admin_client):
    form = await _current_form(admin_client)
    form.update({'SESSION_IDLE_TIMEOUT': '8h', 'SESSION_ABSOLUTE_TIMEOUT': '30m'})

    response = await admin_client.post('/api/v1/auths/admin/config', json=form)
    assert response.status_code == 400
    # Nothing was persisted.
    assert await Config.get('auth.session_idle_timeout') != '8h'


async def test_admin_empty_value_disables_limit(frozen_clock, admin_client):
    await Config.upsert({'auth.session_idle_timeout': '30m'})
    form = await _current_form(admin_client)
    form.update({'SESSION_IDLE_TIMEOUT': '', 'SESSION_ABSOLUTE_TIMEOUT': ''})

    response = await admin_client.post('/api/v1/auths/admin/config', json=form)
    assert response.status_code == 200, response.text
    assert await Config.get('auth.session_idle_timeout') == ''
    assert await Config.get('auth.session_absolute_timeout') == ''
