"""Regression tests for per-group "exclude OAuth sync" marking.

The scenario under test (from the task): an admin maintains a manual
workgroup that OAuth login group reconciliation used to wipe on every sign-in.
Groups can now be flagged ``exclude_oauth_sync`` individually:

* flagged groups keep their manual memberships across logins and IdP changes,
  in both directions (sync neither removes nor adds them by claim name);
* unflagged mapped groups keep being reconciled by the IdP (add/remove);
* only group-management permission (admin, matching the existing groups
  router) can toggle the marker;
* toggling writes the marker only -- memberships and effective permissions
  of existing members are unchanged;
* missing/deleted/foreign group IDs can neither be toggled nor re-injected
  by name-based sync.

The central scenario uses two groups and two users across three consecutive
simulated OAuth logins with changing IdP group claims, exercising the real
``OAuthManager.update_user_groups`` implementation and the real async model
layer on SQLite.
"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from open_webui.config import DEFAULT_USER_PERMISSIONS
from open_webui.models.groups import Group, GroupForm, GroupHierarchyError, GroupMember, Groups
from open_webui.routers import groups as groups_router
from open_webui.utils import auth as auth_utils
from open_webui.utils import oauth as oauth_module
from open_webui.utils.access_control import get_permissions

ADMIN_ID = 'admin-uid-0001'
ALICE = 'user-alice-0001'
BOB = 'user-bob-0002'

# Group A: IdP-mapped, sync enabled (the "remaining mapped group").
MAPPED_NAME = 'idp-mapped-team'
# Group B: admin-maintained manual workgroup, excluded from OAuth sync.
MANUAL_NAME = 'manual-workgroup'
# A claim name that exists only in the IdP and has no local group.
OTHER_IDP_NAME = 'idp-other-team'
# An excluded group whose name the IdP happens to report -- sync must not add.
EXCLUDED_CLAIM_NAME = 'manual-only-claim-team'

MAPPED_PERMISSION_KEY = ('features', 'mapped_group_feature')
MANUAL_PERMISSION_KEY = ('features', 'manual_group_feature')


class FakeUser:
    def __init__(self, user_id: str, role: str = 'admin', name: str | None = None, email: str | None = None):
        self.id = user_id
        self.role = role
        self.name = name or user_id
        self.email = email or f'{user_id}@example.com'


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_schema(monkeypatch):
    """Create only the group tables in the disposable SQLite database.

    The group feature under test touches ``group`` and ``group_member`` only;
    creating the whole ``Base.metadata`` would pull in unrelated models whose
    foreign keys are only resolvable when every router module is imported.

    Session-refresh side effects (socket disconnects / redis) are replaced
    with a no-op; the group behavior under test is entirely DB-backed.
    """

    async def _no_refresh(user_ids):
        return None

    import open_webui.models.groups as groups_model
    from open_webui.internal.db import async_engine
    from open_webui.models.access_grants import AccessGrant
    from open_webui.models.groups import Group, GroupMember

    monkeypatch.setattr(groups_model, 'refresh_group_sessions', _no_refresh)

    async with async_engine.begin() as conn:
        await conn.run_sync(lambda sync_conn: AccessGrant.__table__.create(sync_conn, checkfirst=True))
        await conn.run_sync(lambda sync_conn: GroupMember.__table__.create(sync_conn, checkfirst=True))
        await conn.run_sync(lambda sync_conn: Group.__table__.create(sync_conn, checkfirst=True))
        # Unique data per test: clear rows (members/grants first).
        await conn.execute(AccessGrant.__table__.delete())
        await conn.execute(GroupMember.__table__.delete())
        await conn.execute(Group.__table__.delete())

    yield

    async with async_engine.begin() as conn:
        await conn.execute(AccessGrant.__table__.delete())
        await conn.execute(GroupMember.__table__.delete())
        await conn.execute(Group.__table__.delete())


@pytest.fixture
async def group_api(db_schema):
    """Minimal FastAPI app mounting only the groups router with an ASGI client."""
    app = FastAPI()
    app.include_router(groups_router.router, prefix='/api/v1/groups')
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://testserver') as client:
        yield client, app


def _patch_oauth_sync(monkeypatch, *, group_creation: bool = False):
    """Point OAuth group sync at a controlled runtime config and silence events."""

    runtime_config = SimpleNamespace(
        OAUTH_GROUPS_CLAIM='groups',
        OAUTH_BLOCKED_GROUPS=[],
        ENABLE_OAUTH_GROUP_CREATION=group_creation,
        OAUTH_GROUP_DEFAULT_SHARE='members',
    )

    async def _fake_runtime_config():
        return runtime_config

    async def _fake_publish_event(*args, **kwargs):
        return None

    monkeypatch.setattr(oauth_module, 'get_oauth_runtime_config', _fake_runtime_config)
    monkeypatch.setattr(oauth_module, 'publish_event', _fake_publish_event)


async def _oauth_login(user_id: str, claim_groups: list[str], monkeypatch):
    """Run one OAuth login's group reconciliation against the real manager."""
    _patch_oauth_sync(monkeypatch)
    manager = oauth_module.OAuthManager.__new__(oauth_module.OAuthManager)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    await manager.update_user_groups(
        request,
        SimpleNamespace(id=user_id),
        {'groups': claim_groups},
        DEFAULT_USER_PERMISSIONS,
        db=None,
        token_claims=None,
    )


async def _membership_names(user_id: str) -> set[str]:
    return {group.name for group in await Groups.get_groups_by_member_id(user_id)}


def _feature_flag(permissions: dict, key: tuple[str, str]) -> bool:
    node = permissions
    for part in key:
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return node is True


# ---------------------------------------------------------------------------
# The headline scenario: two groups, two users, three consecutive logins
# ---------------------------------------------------------------------------


async def test_two_groups_two_users_three_logins(db_schema, monkeypatch):
    mapped = await Groups.insert_new_group(
        ADMIN_ID,
        GroupForm(
            name=MAPPED_NAME,
            description='IdP-managed mapped group',
            permissions={'features': {MAPPED_PERMISSION_KEY[1]: True}},
        ),
    )
    manual = await Groups.insert_new_group(
        ADMIN_ID,
        GroupForm(
            name=MANUAL_NAME,
            description='Admin-maintained manual workgroup',
            permissions={'features': {MANUAL_PERMISSION_KEY[1]: True}},
        ),
    )

    # The administrator hand-adds both users to the manual workgroup.
    await Groups.add_users_to_group(manual.id, [ALICE, BOB])

    # Permission/membership snapshot BEFORE flipping the marker.
    manual_before = await Groups.get_group_by_id(manual.id)
    alice_perms_before = await get_permissions(ALICE, DEFAULT_USER_PERMISSIONS)
    bob_perms_before = await get_permissions(BOB, DEFAULT_USER_PERMISSIONS)
    assert await _membership_names(ALICE) == {MANUAL_NAME}
    assert await _membership_names(BOB) == {MANUAL_NAME}
    assert _feature_flag(alice_perms_before, MANUAL_PERMISSION_KEY) is True
    assert _feature_flag(bob_perms_before, MANUAL_PERMISSION_KEY) is True

    # The admin marks the manual group as excluded from OAuth sync.
    toggled = await Groups.set_group_exclude_oauth_sync(manual.id, True)
    assert toggled is not None and toggled.exclude_oauth_sync is True

    # Toggling the marker must not change memberships or effective permissions:
    # existing members are neither elevated nor demoted by the switch itself.
    manual_after = await Groups.get_group_by_id(manual.id)
    assert manual_after.permissions == manual_before.permissions
    assert manual_after.exclude_oauth_sync is True
    alice_perms_after_toggle = await get_permissions(ALICE, DEFAULT_USER_PERMISSIONS)
    bob_perms_after_toggle = await get_permissions(BOB, DEFAULT_USER_PERMISSIONS)
    assert alice_perms_after_toggle == alice_perms_before
    assert bob_perms_after_toggle == bob_perms_before
    assert await _membership_names(ALICE) == {MANUAL_NAME}
    assert await _membership_names(BOB) == {MANUAL_NAME}

    # IdP claim evolution over three consecutive logins (per user).
    alice_claims = [
        [MAPPED_NAME],  # login 1: IdP grants the mapped group
        [OTHER_IDP_NAME],  # login 2: IdP revokes the mapped group (reports another)
        [MAPPED_NAME],  # login 3: IdP grants it again
    ]
    bob_claims = [
        [MAPPED_NAME],  # login 1
        [MAPPED_NAME, OTHER_IDP_NAME],  # login 2: mapped group still present
        [OTHER_IDP_NAME],  # login 3: mapped group revoked
    ]
    expected_alice = [
        {MANUAL_NAME, MAPPED_NAME},
        {MANUAL_NAME},
        {MANUAL_NAME, MAPPED_NAME},
    ]
    expected_bob = [
        {MANUAL_NAME, MAPPED_NAME},
        {MANUAL_NAME, MAPPED_NAME},
        {MANUAL_NAME},
    ]
    expected_alice_mapped_access = [True, False, True]
    expected_bob_mapped_access = [True, True, False]

    for login_index in range(3):
        await _oauth_login(ALICE, alice_claims[login_index], monkeypatch)
        await _oauth_login(BOB, bob_claims[login_index], monkeypatch)

        alice_groups = await _membership_names(ALICE)
        bob_groups = await _membership_names(BOB)
        assert alice_groups == expected_alice[login_index], (login_index, ALICE, alice_groups)
        assert bob_groups == expected_bob[login_index], (login_index, BOB, bob_groups)

        alice_perms = await get_permissions(ALICE, DEFAULT_USER_PERMISSIONS)
        bob_perms = await get_permissions(BOB, DEFAULT_USER_PERMISSIONS)

        # The manual workgroup's permission survives every login for both users.
        assert _feature_flag(alice_perms, MANUAL_PERMISSION_KEY) is True
        assert _feature_flag(bob_perms, MANUAL_PERMISSION_KEY) is True
        # The mapped group's permission tracks IdP membership exactly.
        assert _feature_flag(alice_perms, MAPPED_PERMISSION_KEY) == expected_alice_mapped_access[login_index]
        assert _feature_flag(bob_perms, MAPPED_PERMISSION_KEY) == expected_bob_mapped_access[login_index]

    # Final persisted state: marker flags and direct membership counts.
    final_mapped = await Groups.get_group_by_id(mapped.id)
    final_manual = await Groups.get_group_by_id(manual.id)
    assert final_mapped.exclude_oauth_sync is False
    assert final_manual.exclude_oauth_sync is True

    mapped_members = set(await Groups.get_group_user_ids_by_id(mapped.id))
    manual_members = set(await Groups.get_group_user_ids_by_id(manual.id))
    assert mapped_members == {ALICE}  # Alice re-gained it on login 3; Bob lost it
    assert manual_members == {ALICE, BOB}  # manual memberships never touched

    # The manual group's permissions were never rewritten by sync backfill.
    assert (await Groups.get_group_by_id(manual.id)).permissions == manual_before.permissions


async def test_excluded_group_is_not_added_when_claim_names_it(db_schema, monkeypatch):
    """Exclusion is bidirectional: a flagged group named by the IdP is not auto-joined."""
    excluded = await Groups.insert_new_group(
        ADMIN_ID, GroupForm(name=EXCLUDED_CLAIM_NAME, description='manually maintained')
    )
    mapped = await Groups.insert_new_group(ADMIN_ID, GroupForm(name=MAPPED_NAME, description='mapped'))
    await Groups.set_group_exclude_oauth_sync(excluded.id, True)

    # Alice is only in the mapped group initially.
    await Groups.add_users_to_group(mapped.id, [ALICE])

    await _oauth_login(ALICE, [MAPPED_NAME, EXCLUDED_CLAIM_NAME], monkeypatch)

    names = await _membership_names(ALICE)
    assert names == {MAPPED_NAME}
    assert EXCLUDED_CLAIM_NAME not in names

    # A second login where the claim drops everything still keeps the state
    # exactly as reconciled (the excluded group was never a membership target).
    await _oauth_login(ALICE, [OTHER_IDP_NAME], monkeypatch)
    assert await _membership_names(ALICE) == set()


# ---------------------------------------------------------------------------
# Authorization and HTTP contract for the toggle
# ---------------------------------------------------------------------------


async def test_toggle_endpoint_requires_admin_and_validates_group(group_api):
    client, app = group_api
    group = await Groups.insert_new_group(ADMIN_ID, GroupForm(name='authz-group', description=''))
    toggle_url = f'/api/v1/groups/id/{group.id}/oauth-sync'

    # Anonymous call -> 401 from the real authentication dependency chain.
    response = await client.post(toggle_url, json={'exclude_oauth_sync': True})
    assert response.status_code == 401

    # Authenticated non-admin -> rejected by get_admin_user; marker unchanged.
    app.dependency_overrides[auth_utils.get_current_user] = lambda: FakeUser(ALICE, role='user')
    response = await client.post(toggle_url, json={'exclude_oauth_sync': True})
    assert response.status_code in (401, 403), response.text
    assert (await Groups.get_group_by_id(group.id)).exclude_oauth_sync is False

    # Admin can toggle on and off; the response carries the persisted marker.
    app.dependency_overrides[auth_utils.get_current_user] = lambda: FakeUser(ADMIN_ID, role='admin')
    response = await client.post(toggle_url, json={'exclude_oauth_sync': True})
    assert response.status_code == 200, response.text
    assert response.json()['exclude_oauth_sync'] is True
    assert (await Groups.get_group_by_id(group.id)).exclude_oauth_sync is True

    response = await client.post(toggle_url, json={'exclude_oauth_sync': False})
    assert response.status_code == 200, response.text
    assert response.json()['exclude_oauth_sync'] is False

    # Listing groups exposes the marker with a default of False everywhere.
    response = await client.get('/api/v1/groups/')
    assert response.status_code == 200
    listed = response.json()
    assert len(listed) >= 1
    assert all('exclude_oauth_sync' in item for item in listed)

    # A deleted/foreign group ID -> 404 and nothing is created or re-injected.
    response = await client.post(
        '/api/v1/groups/id/does-not-exist-tenant-42/oauth-sync',
        json={'exclude_oauth_sync': True},
    )
    assert response.status_code == 404
    assert await Groups.get_group_by_id('does-not-exist-tenant-42') is None

    # Malformed body -> validation error, not a toggled marker.
    response = await client.post(toggle_url, json={'exclude_oauth_sync': 'yes-please'})
    assert response.status_code == 422


async def test_generic_group_update_preserves_marker_when_omitted(group_api):
    """Internal OAuth permission backfill posts GroupUpdateForm without the marker.

    The update form models the marker as Optional with exclude_none dumping, so
    an omitted field must leave the stored flag untouched. An explicit value
    through the standard update endpoint still works, and non-admins cannot
    use that endpoint to flip the marker either.
    """
    client, app = group_api
    group = await Groups.insert_new_group(
        ADMIN_ID, GroupForm(name='update-marker-group', description='d', exclude_oauth_sync=True)
    )
    update_url = f'/api/v1/groups/id/{group.id}/update'

    app.dependency_overrides[auth_utils.get_current_user] = lambda: FakeUser(ADMIN_ID, role='admin')

    # Payload shape used by OAuth/LDAP sync backfill: no marker field.
    response = await client.post(
        update_url,
        json={'name': 'update-marker-group', 'description': 'd', 'permissions': {}},
    )
    assert response.status_code == 200, response.text
    assert response.json()['exclude_oauth_sync'] is True
    assert (await Groups.get_group_by_id(group.id)).exclude_oauth_sync is True

    # Explicit marker change through the ordinary update form.
    response = await client.post(
        update_url,
        json={'name': 'update-marker-group', 'description': 'd', 'exclude_oauth_sync': False},
    )
    assert response.status_code == 200, response.text
    assert response.json()['exclude_oauth_sync'] is False

    # A regular user cannot flip the marker via the generic update endpoint.
    app.dependency_overrides[auth_utils.get_current_user] = lambda: FakeUser(ALICE, role='user')
    response = await client.post(
        update_url,
        json={'name': 'update-marker-group', 'exclude_oauth_sync': True},
    )
    assert response.status_code in (401, 403), response.text
    assert (await Groups.get_group_by_id(group.id)).exclude_oauth_sync is False


# ---------------------------------------------------------------------------
# Shared reconciliation primitive (LDAP / trusted-header sync) and
# deleted / cross-database group ID safety
# ---------------------------------------------------------------------------


async def test_sync_by_group_names_preserves_excluded_memberships(db_schema):
    excluded = await Groups.insert_new_group(ADMIN_ID, GroupForm(name='primitive-manual', description=''))
    mapped = await Groups.insert_new_group(ADMIN_ID, GroupForm(name='primitive-mapped', description=''))
    excluded_claim = await Groups.insert_new_group(
        ADMIN_ID, GroupForm(name=EXCLUDED_CLAIM_NAME, description='flagged and name-matched')
    )
    await Groups.set_group_exclude_oauth_sync(excluded.id, True)
    await Groups.set_group_exclude_oauth_sync(excluded_claim.id, True)
    await Groups.add_users_to_group(excluded.id, [ALICE])
    await Groups.add_users_to_group(mapped.id, [ALICE])

    # IdP reports only the mapped name: the excluded manual group survives.
    assert await Groups.sync_groups_by_group_names(ALICE, ['primitive-mapped']) is True
    assert await _membership_names(ALICE) == {'primitive-manual', 'primitive-mapped'}

    # IdP reports a flagged group name too: it must not be auto-added, and the
    # mapped group is reconciled away when it is no longer reported.
    await Groups.sync_groups_by_group_names(ALICE, ['primitive-mapped', EXCLUDED_CLAIM_NAME])
    assert await _membership_names(ALICE) == {'primitive-manual', 'primitive-mapped'}

    # Empty claim set removes managed groups but keeps every excluded one.
    await Groups.sync_groups_by_group_names(ALICE, [])
    assert await _membership_names(ALICE) == {'primitive-manual'}


async def test_deleted_or_foreign_group_ids_are_not_reinjected(db_schema):
    doomed = await Groups.insert_new_group(ADMIN_ID, GroupForm(name='doomed-manual', description=''))
    await Groups.set_group_exclude_oauth_sync(doomed.id, True)
    await Groups.add_users_to_group(doomed.id, [ALICE, BOB])
    doomed_id = doomed.id

    await Groups.delete_group_by_id(doomed_id)

    assert await Groups.get_group_by_id(doomed_id) is None
    assert await Groups.get_group_user_ids_by_id(doomed_id) == []

    # Toggling the marker on a deleted id raises a 404-class hierarchy error.
    with pytest.raises(GroupHierarchyError) as exc_info:
        await Groups.set_group_exclude_oauth_sync(doomed_id, True)
    assert exc_info.value.status_code == 404

    # A group id that does not exist in this database (e.g. from another
    # tenant/environment) is rejected the same way and never inserted.
    foreign_id = 'foreign-tenant-group-id-from-elsewhere'
    with pytest.raises(GroupHierarchyError):
        await Groups.set_group_exclude_oauth_sync(foreign_id, True)
    assert await Groups.get_group_by_id(foreign_id) is None

    # Name-based sync against the deleted group's name cannot resurrect it
    # or leave membership rows pointing at a missing group.
    await Groups.sync_groups_by_group_names(ALICE, ['doomed-manual'])
    assert await Groups.get_group_by_name('doomed-manual') is None

    from open_webui.internal.db import AsyncSessionLocal
    from sqlalchemy import select

    async with AsyncSessionLocal() as session:
        orphan_members = (
            (await session.execute(select(GroupMember).where(~GroupMember.group_id.in_(select(Group.id)))))
            .scalars()
            .all()
        )
    assert orphan_members == []
