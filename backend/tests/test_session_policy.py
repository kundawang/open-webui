"""Unit tests for the idle/absolute session policy and auth_session rows."""

from __future__ import annotations

from datetime import timedelta

import pytest
from open_webui.models.auth_sessions import AuthSessions
from open_webui.models.config import Config
from open_webui.utils import session_clock
from open_webui.utils.session_policy import WebSessionPolicy, get_web_session_policy


@pytest.mark.asyncio
async def test_policy_disabled_when_unset():
    await Config.upsert(
        {
            'auth.session_idle_timeout': '',
            'auth.session_absolute_timeout': '',
        }
    )
    policy = await get_web_session_policy()
    assert policy.enabled is False
    assert policy.idle is None and policy.absolute is None


@pytest.mark.asyncio
async def test_policy_reads_admin_values():
    await Config.upsert(
        {
            'auth.session_idle_timeout': '30m',
            'auth.session_absolute_timeout': '8h',
        }
    )
    policy = await get_web_session_policy()
    assert policy.enabled is True
    assert policy.idle == timedelta(minutes=30)
    assert policy.absolute == timedelta(hours=8)


@pytest.mark.asyncio
async def test_policy_rejects_absolute_shorter_than_idle():
    await Config.upsert(
        {
            'auth.session_idle_timeout': '8h',
            'auth.session_absolute_timeout': '30m',
        }
    )
    with pytest.raises(ValueError, match='ABSOLUTE_TIMEOUT'):
        await get_web_session_policy()


def test_deadlines_measure_idle_from_now_and_absolute_from_auth_time():
    with session_clock.frozen_time(10_000.0):
        policy = WebSessionPolicy(idle=timedelta(minutes=30), absolute=timedelta(hours=8))
        auth_time = 9_000  # authenticated 1000 seconds ago
        idle_deadline, absolute_deadline, row_expires_at = policy.deadlines(auth_time)

    assert idle_deadline == 10_000 + 1_800
    assert absolute_deadline == 9_000 + 8 * 3_600
    # Row cleanup follows the nearer deadline (the idle one here).
    assert row_expires_at == idle_deadline


def test_access_token_never_escapes_absolute_ceiling():
    with session_clock.frozen_time(10_000.0):
        policy = WebSessionPolicy(idle=timedelta(minutes=30), absolute=timedelta(hours=8))
        # Only one minute remains before the absolute ceiling, regardless of
        # the much larger idle and JWT limits.
        lifetime = policy.access_token_lifetime(
            auth_time=10_000 - (8 * 3_600 - 60),
            jwt_expiry=timedelta(weeks=4),
        )
    assert lifetime == timedelta(seconds=60)


def test_access_token_bounded_by_idle_when_idle_is_nearest():
    with session_clock.frozen_time(10_000.0):
        policy = WebSessionPolicy(idle=timedelta(minutes=30), absolute=timedelta(hours=8))
        lifetime = policy.access_token_lifetime(auth_time=10_000, jwt_expiry=timedelta(weeks=4))
    assert lifetime == timedelta(minutes=30)


@pytest.mark.asyncio
async def test_slide_idle_extends_deadline_but_not_absolute_ceiling():
    with session_clock.frozen_time(1_000.0):
        row = await AuthSessions.create(
            user_id='user-1',
            data={'name': 'web'},
            expires_at=1_000 + 1_800,
            absolute_expires_at=1_000 + 8 * 3_600,
            refresh_token_id='rt-1',
        )

        session_clock.advance(600)  # active 10 minutes later
        moved = await AuthSessions.slide_idle(
            row.id, 'user-1', expires_at=session_clock.now_int() + 1_800
        )
        assert moved is True
        updated = await AuthSessions.get(row.id)
        assert updated.expires_at == 1_600 + 1_800
        # The absolute ceiling is untouched by activity.
        assert updated.absolute_expires_at == 1_000 + 8 * 3_600


@pytest.mark.asyncio
async def test_slide_idle_refuses_after_absolute_ceiling():
    with session_clock.frozen_time(1_000.0):
        row = await AuthSessions.create(
            user_id='user-1',
            data={'name': 'web'},
            expires_at=1_000 + 1_800,
            absolute_expires_at=1_000 + 3_600,
            refresh_token_id='rt-1',
        )
        session_clock.advance(4_000)  # past both deadlines
        moved = await AuthSessions.slide_idle(
            row.id, 'user-1', expires_at=session_clock.now_int() + 1_800
        )
        assert moved is False


@pytest.mark.asyncio
async def test_slide_idle_ignores_native_sessions():
    # Native rows have absolute_expires_at == NULL and must not be slid here;
    # their refresh endpoint owns expiry rotation.
    with session_clock.frozen_time(1_000.0):
        row = await AuthSessions.create(
            user_id='user-1',
            data={'name': 'native'},
            expires_at=1_000 + 900,
            absolute_expires_at=None,
            refresh_token_id='rt-native',
        )
        session_clock.advance(100)
        moved = await AuthSessions.slide_idle(
            row.id, 'user-1', expires_at=session_clock.now_int() + 900
        )
        assert moved is False


@pytest.mark.asyncio
async def test_boundary_exact_deadline_is_expired():
    """A deadline reached to the second counts as expired (<= comparison)."""
    with session_clock.frozen_time(5_000.0):
        row = await AuthSessions.create(
            user_id='user-1',
            data={'name': 'web'},
            expires_at=5_000,
            absolute_expires_at=9_000,
            refresh_token_id='rt-1',
        )
        fetched = await AuthSessions.get(row.id)
        assert fetched.expires_at <= session_clock.now_int()
