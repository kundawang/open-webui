"""End-to-end verification of the admin-assignable 'private group channels only' constraint.

Covers, against a real (temporary SQLite) database:
- admin / restricted member / unrestricted member each creating a group channel
- restricted member attempting to flip a private group channel to public via the API
- channel duplication (which funnels through the create endpoint) by a restricted user
- existing public channels keeping their visibility after the config is tightened
- denial responses not leaking private membership information
- the actual visible scope of each resulting channel

Run with: pytest backend/tests/test_channel_visibility_permissions.py
"""

import asyncio
import os
import tempfile
import time
import uuid
from types import SimpleNamespace

import pytest

# The database URL and friends are read when open_webui modules are first
# imported, so point them at throwaway values before any open_webui import.
_TMP_DIR = tempfile.mkdtemp(prefix='open-webui-channel-test-')
os.environ['DATA_DIR'] = _TMP_DIR
os.environ['DATABASE_URL'] = f'sqlite:///{_TMP_DIR}/webui.db'
os.environ.setdefault('WEBUI_SECRET_KEY', 'channel-visibility-test-secret')
os.environ.setdefault('USE_SLIM_DOCKER', 'true')  # avoid heavyweight vector-db imports

from fastapi import HTTPException  # noqa: E402
from open_webui.constants import ERROR_MESSAGES  # noqa: E402
from open_webui.internal.db import Base, async_engine, get_async_db  # noqa: E402
from open_webui.models.channels import ChannelForm, Channels, CreateChannelForm  # noqa: E402
from open_webui.models.config import Config  # noqa: E402
from open_webui.models.groups import Group, GroupMember  # noqa: E402
from open_webui.models.users import Users  # noqa: E402
from open_webui.routers import channels as channels_router  # noqa: E402


async def _noop(*args, **kwargs):
    return None


def _patch_side_effects(monkeypatch):
    """Replace socket/event side effects; the DB-backed logic under test stays real."""
    monkeypatch.setattr(channels_router, 'publish_event', _noop)
    monkeypatch.setattr(channels_router, 'emit_to_users', _noop)
    monkeypatch.setattr(channels_router, 'enter_room_for_users', _noop)
    monkeypatch.setattr(channels_router, 'encryption', SimpleNamespace(invalidate=_noop))


async def _make_user(user_id, role):
    user = await Users.insert_new_user(
        id=user_id,
        name=f'user-{user_id}',
        email=f'{user_id}@example.com',
        role=role,
    )
    assert user is not None
    return user


async def _run_scenario():
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Channels are enabled; by default members may use channels but may NOT
    # create public group channels (the admin-configured constraint).
    await Config.upsert(
        {
            'channels.enable': True,
            'user.permissions': {'features': {'channels': True, 'public_channels': False}},
        }
    )

    admin = await _make_user('admin-user', 'admin')
    restricted = await _make_user('restricted-user', 'user')
    unrestricted = await _make_user('unrestricted-user', 'user')
    outsider = await _make_user('outsider-user', 'user')

    # The admin assigns the 'public_channels' permission to a group; the
    # unrestricted member inherits it through membership.
    now = int(time.time())
    group_id = str(uuid.uuid4())
    async with get_async_db() as db:
        db.add(
            Group(
                id=group_id,
                user_id=admin.id,
                name='channel-managers',
                description='may create public channels',
                permissions={'features': {'public_channels': True}},
                created_at=now,
                updated_at=now,
            )
        )
        db.add(
            GroupMember(
                id=str(uuid.uuid4()),
                group_id=group_id,
                user_id=unrestricted.id,
                created_at=now,
                updated_at=now,
            )
        )
        await db.commit()

    async with get_async_db() as db:
        # --- Admin: can create a public group channel, and it stays public ---
        admin_channel = await channels_router.create_new_channel(
            None,
            CreateChannelForm(type='group', name='admin-public', is_private=False),
            user=admin,
            db=db,
        )
        assert admin_channel.is_private is False

        # Admin: can rename it while keeping it public (update path).
        admin_channel = await channels_router.update_channel_by_id(
            None,
            admin_channel.id,
            ChannelForm(name='admin-public', is_private=False),
            user=admin,
            db=db,
        )
        assert admin_channel.is_private is False

        # --- Restricted member: cannot create a public group channel ---
        member_ids = {restricted.id, outsider.id}
        with pytest.raises(HTTPException) as exc_info:
            await channels_router.create_new_channel(
                None,
                CreateChannelForm(
                    type='group',
                    name='restricted-public',
                    is_private=False,
                    user_ids=[outsider.id],
                ),
                user=restricted,
                db=db,
            )
        assert exc_info.value.status_code == 403
        # The denial must not leak the (private) membership or channel details.
        detail = str(exc_info.value.detail)
        assert detail == ERROR_MESSAGES.ACCESS_PROHIBITED
        for leaked in (*member_ids, 'restricted-user@example.com', 'outsider-user@example.com'):
            assert leaked not in detail
        # And no channel was actually created.
        assert all(c.name != 'restricted-public' for c in await Channels.get_channels(db=db))

        # --- Restricted member: duplication of a public channel is also blocked ---
        # Duplicating a channel re-creates it with copied settings via /create.
        with pytest.raises(HTTPException) as exc_info:
            await channels_router.create_new_channel(
                None,
                CreateChannelForm(
                    type='group',
                    name=f'{admin_channel.name}-copy',
                    is_private=admin_channel.is_private,
                ),
                user=restricted,
                db=db,
            )
        assert exc_info.value.status_code == 403

        # --- Restricted member: can create a private group channel ---
        restricted_channel = await channels_router.create_new_channel(
            None,
            CreateChannelForm(type='group', name='restricted-private', is_private=True),
            user=restricted,
            db=db,
        )
        assert restricted_channel.is_private is True

        # --- Restricted member: cannot flip private -> public via the API ---
        with pytest.raises(HTTPException) as exc_info:
            await channels_router.update_channel_by_id(
                None,
                restricted_channel.id,
                ChannelForm(name='restricted-private', is_private=False),
                user=restricted,
                db=db,
            )
        assert exc_info.value.status_code == 403
        assert str(exc_info.value.detail) == ERROR_MESSAGES.ACCESS_PROHIBITED
        # The channel is still private afterwards.
        assert (await Channels.get_channel_by_id(restricted_channel.id, db=db)).is_private is True

        # Omitting is_private must not silently widen visibility either.
        await channels_router.update_channel_by_id(
            None,
            restricted_channel.id,
            ChannelForm(name='restricted-private-renamed'),
            user=restricted,
            db=db,
        )
        renamed = await Channels.get_channel_by_id(restricted_channel.id, db=db)
        assert renamed.name == 'restricted-private-renamed'
        assert renamed.is_private is True

        # --- Unrestricted member (permission via group): original rules apply ---
        public_channel = await channels_router.create_new_channel(
            None,
            CreateChannelForm(type='group', name='member-public', is_private=False),
            user=unrestricted,
            db=db,
        )
        assert public_channel.is_private is False

        private_channel = await channels_router.create_new_channel(
            None,
            CreateChannelForm(type='group', name='member-private', is_private=True),
            user=unrestricted,
            db=db,
        )
        flipped = await channels_router.update_channel_by_id(
            None,
            private_channel.id,
            ChannelForm(name='member-private', is_private=False),
            user=unrestricted,
            db=db,
        )
        assert flipped.is_private is False

        # --- Actual visible scope: group channels stay membership-scoped ---
        restricted_visible = {c.id for c in await Channels.get_channels_by_user_id(restricted.id, db=db)}
        assert restricted_channel.id in restricted_visible
        assert admin_channel.id not in restricted_visible
        assert public_channel.id not in restricted_visible

        outsider_visible = {c.id for c in await Channels.get_channels_by_user_id(outsider.id, db=db)}
        assert outsider_visible == set()

        # A non-member cannot read the group channel through the API either.
        with pytest.raises(HTTPException) as exc_info:
            await channels_router.get_channel_by_id(None, public_channel.id, user=outsider, db=db)
        assert exc_info.value.status_code == 403

        # --- Tightening the config must not silently change existing channels ---
        # The unrestricted member loses the permission (group now grants nothing).
        async with get_async_db() as db2:
            group = await db2.get(Group, group_id)
            group.permissions = {}
            await db2.commit()

        # The existing public channel is still public and still editable by its owner.
        still_public = await Channels.get_channel_by_id(public_channel.id, db=db)
        assert still_public.is_private is False
        updated = await channels_router.update_channel_by_id(
            None,
            public_channel.id,
            ChannelForm(name='member-public-renamed', is_private=False),
            user=unrestricted,
            db=db,
        )
        assert updated.is_private is False

        # But the now-restricted owner can no longer make a private channel public:
        # making it private is allowed, flipping it back is not.
        made_private = await channels_router.update_channel_by_id(
            None,
            public_channel.id,
            ChannelForm(name='member-public-renamed', is_private=True),
            user=unrestricted,
            db=db,
        )
        assert made_private.is_private is True
        with pytest.raises(HTTPException) as exc_info:
            await channels_router.update_channel_by_id(
                None,
                public_channel.id,
                ChannelForm(name='member-public-renamed', is_private=False),
                user=unrestricted,
                db=db,
            )
        assert exc_info.value.status_code == 403
        assert (await Channels.get_channel_by_id(public_channel.id, db=db)).is_private is True


def test_channel_visibility_permissions(monkeypatch):
    _patch_side_effects(monkeypatch)
    asyncio.run(_run_scenario())
