"""Unit tests for the stdlib-only MCP read-only consent engine.

These tests run with the system pytest and no Open WebUI dependency stack:
the engine module is loaded directly from ``backend/open_webui/utils``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
ENGINE_PATH = BACKEND_DIR / 'open_webui' / 'utils' / 'mcp_consent.py'


def _load_engine():
    try:  # pragma: no cover - full backend environment
        from open_webui.utils import mcp_consent as engine  # type: ignore

        return engine
    except Exception:
        spec = importlib.util.spec_from_file_location('mcp_consent_engine_unittest', ENGINE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module


E = _load_engine()


def make_tool(name='list_events', *, read_only=True, schema=None, annotations=None):
    if annotations is None:
        annotations = {'readOnlyHint': read_only} if read_only is not None else {}
    return E.ToolDescriptor(
        name=name,
        parameters=schema
        or {
            'type': 'object',
            'properties': {'start': {'type': 'string'}, 'end': {'type': 'string'}},
            'required': ['start', 'end'],
        },
        annotations=annotations,
    )


def make_request(**overrides):
    params = dict(
        user_id='alice',
        app_id='calendar',
        connection_id='conn-work',
        tool_name='list_events',
        arguments={'start': 't', 'end': 't2'},
        session_id='sess-1',
        session_owner_id='alice',
    )
    params.update(overrides)
    return E.CallRequest(**params)


# ---------------------------------------------------------------------------
# Scope / identity
# ---------------------------------------------------------------------------


def test_scope_requires_non_empty_identities():
    with pytest.raises(ValueError):
        E.ConsentScope('', 'app', 'conn')
    with pytest.raises(ValueError):
        E.ConsentScope('user', 'app', '  ')


def test_scope_key_is_exact_triple_and_round_trips():
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    assert scope.key() == ('alice', 'calendar', 'conn-work')
    assert E.ConsentScope.from_dict(scope.to_dict()) == scope


# ---------------------------------------------------------------------------
# Tool classification / fingerprint
# ---------------------------------------------------------------------------


def test_classify_prefers_mcp_annotation():
    tool = make_tool('list_events', annotations={'readOnlyHint': True})
    assert E.classify_tool(tool)[0] == 'read'
    assert E.classify_tool(tool)[1] == 'mcp-annotation'


def test_classify_write_annotation_and_destructive():
    assert E.classify_tool(make_tool('do_stuff', annotations={'readOnlyHint': False}))[0] == 'write'
    assert E.classify_tool(make_tool('delete_it', annotations={'destructiveHint': True}))[0] == 'write'


def test_classify_name_heuristics_when_no_annotations():
    assert E.classify_tool(make_tool('search_events', annotations={}))[0] == 'read'
    assert E.classify_tool(make_tool('create_event', annotations={}))[0] == 'write'
    assert E.classify_tool(make_tool('sync_calendar', annotations={}))[0] == 'unknown'


def test_annotation_conflict_is_flagged():
    tool = make_tool('delete_everything', annotations={'readOnlyHint': True})
    classification, _source, signals = E.classify_tool(tool)
    assert classification == 'read'
    assert E.RISK_CLASSIFICATION_CONFLICT in signals


def test_fingerprint_changes_with_schema_and_annotations_but_not_description():
    a = make_tool(schema={'type': 'object', 'properties': {'x': {'type': 'string'}}})
    b = make_tool(schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}})
    c = make_tool(annotations={'readOnlyHint': True, 'idempotentHint': True})
    d = make_tool(annotations={'readOnlyHint': True})
    described = E.ToolDescriptor(
        name='list_events', parameters=a.parameters, annotations=a.annotations, description='different prose'
    )
    assert a.fingerprint != b.fingerprint
    assert a.fingerprint != c.fingerprint
    assert c.fingerprint != d.fingerprint
    assert a.fingerprint == described.fingerprint


def test_from_mcp_definition_accepts_camel_case_input_schema():
    tool = E.ToolDescriptor.from_mcp_definition(
        'get_event',
        {
            'inputSchema': {'type': 'object', 'properties': {'event_id': {'type': 'string'}}},
            'annotations': {'readOnlyHint': True},
        },
    )
    assert tool.parameters['properties']['event_id'] == {'type': 'string'}
    assert tool.annotations['readonlyhint'] is True


# ---------------------------------------------------------------------------
# Parameter risk
# ---------------------------------------------------------------------------


def test_safe_arguments_have_no_risk():
    risk = E.assess_arguments(make_tool(), {'start': 't', 'end': 't2'})
    assert not risk.risky
    assert risk.codes == []


def test_sensitive_parameter_is_flagged_without_value():
    risk = E.assess_arguments(
        make_tool(
            'get_event',
            schema={
                'type': 'object',
                'properties': {'event_id': {'type': 'string'}},
                'required': ['event_id'],
            },
        ),
        {'event_id': 'e1', 'api_key': 'sk-secret-value'},
    )
    assert risk.risky
    assert E.RISK_SENSITIVE_PARAMETER in risk.codes
    # Details name the parameter class/key but the engine never stores values.
    assert all('sk-secret-value' not in detail for detail in risk.details)


def test_undeclared_and_missing_parameters_flagged():
    tool = make_tool()
    risk = E.assess_arguments(tool, {'start': 't'})  # missing required end
    assert E.RISK_MISSING_REQUIRED in risk.codes
    risk2 = E.assess_arguments(tool, {'start': 't', 'end': 't2', 'bogus': 1})
    assert E.RISK_UNDECLARED_PARAMETER in risk2.codes


def test_embedded_mutation_in_action_parameter():
    tool = make_tool(
        'query_schedule',
        schema={
            'type': 'object',
            'properties': {'query': {'type': 'string'}, 'action': {'type': 'string'}},
            'required': ['query'],
        },
    )
    risk = E.assess_arguments(tool, {'query': 'agenda', 'action': 'delete'})
    assert E.RISK_EMBEDDED_MUTATION in risk.codes


def test_non_object_arguments_flagged():
    assert E.assess_arguments(make_tool(), ['not', 'a', 'dict']).codes == [E.RISK_ARGUMENTS_NOT_OBJECT]


# ---------------------------------------------------------------------------
# Pure evaluation
# ---------------------------------------------------------------------------


def inventory():
    return {
        'list_events': make_tool('list_events'),
        'search_events': make_tool(
            'search_events',
            schema={
                'type': 'object',
                'properties': {'query': {'type': 'string'}},
                'required': ['query'],
            },
        ),
        'create_event': make_tool(
            'create_event',
            annotations={'readOnlyHint': False},
            schema={
                'type': 'object',
                'properties': {'title': {'type': 'string'}},
                'required': ['title'],
            },
        ),
    }


def test_first_call_without_grant_asks():
    decision = E.evaluate_consent(make_request(), inventory())
    assert not decision.allowed
    assert decision.reason == E.REASON_NOT_GRANTED


def test_unknown_tool_asks_even_with_grant():
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.grant_readonly(scope, inventory())
    decision = authority.evaluate(make_request(tool_name='nope'), inventory())
    assert decision.reason == E.REASON_UNKNOWN_TOOL


def test_write_tool_asks_under_active_readonly_grant():
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.grant_readonly(scope, inventory())
    decision = authority.evaluate(make_request(tool_name='create_event', arguments={'title': 'x'}), inventory())
    assert decision.reason == E.REASON_WRITE_TOOL


def test_granted_read_with_matching_fingerprint_allows():
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    grant = authority.grant_readonly(scope, inventory())
    decision = authority.evaluate(make_request(), inventory())
    assert decision.allowed
    assert decision.reason == E.REASON_GRANT_MATCH
    assert decision.grant_id == grant.id


def test_schema_drift_requires_new_confirmation():
    catalog = inventory()
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.grant_readonly(scope, catalog)
    # Server changes list_events schema after the grant snapshot.
    catalog['list_events'] = make_tool(
        'list_events',
        schema={
            'type': 'object',
            'properties': {
                'start': {'type': 'string'},
                'end': {'type': 'string'},
                'include_cancelled': {'type': 'boolean'},
            },
            'required': ['start', 'end'],
        },
    )
    decision = authority.evaluate(make_request(), catalog)
    assert decision.reason == E.REASON_SCOPE_CHANGED


def test_new_read_tool_not_in_snapshot_requires_confirmation():
    catalog = inventory()
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.grant_readonly(scope, catalog)
    catalog['get_holidays'] = make_tool(
        'get_holidays',
        schema={
            'type': 'object',
            'properties': {'region': {'type': 'string'}},
            'required': ['region'],
        },
    )
    decision = authority.evaluate(make_request(tool_name='get_holidays', arguments={'region': 'US'}), catalog)
    assert decision.reason == E.REASON_SCOPE_CHANGED


def test_parameter_risk_blocks_auto_allow_under_grant():
    catalog = inventory()
    authority = E.ConsentAuthority()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.grant_readonly(scope, catalog)
    decision = authority.evaluate(make_request(arguments={'start': 't', 'end': 't2', 'token': 'abc'}), catalog)
    assert decision.reason == E.REASON_PARAMETER_RISK
    assert E.RISK_SENSITIVE_PARAMETER in decision.risk_codes


def test_session_owner_mismatch_is_denied_first():
    decision = E.evaluate_consent(make_request(session_owner_id='bob'), inventory())
    assert decision.reason == E.REASON_SESSION_MISMATCH


def test_revoked_grant_reports_revoked_and_takes_effect_next_call():
    store = E.ConsentStore()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    grant = store.grant_readonly(scope, inventory())
    assert store.get_active(scope).id == grant.id
    store.revoke(scope)
    assert store.get_active(scope) is None
    latest = store.get_latest(scope)
    decision = E.evaluate_consent(make_request(), inventory(), None, latest_grant=latest)
    assert decision.reason == E.REASON_GRANT_REVOKED
    # A second live evaluation behaves identically (no cached allow).
    decision2 = E.evaluate_consent(
        make_request(), inventory(), store.get_active(scope), latest_grant=store.get_latest(scope)
    )
    assert decision2.reason == E.REASON_GRANT_REVOKED


def test_grant_does_not_cross_users_or_connections():
    store = E.ConsentStore()
    alice_work = E.ConsentScope('alice', 'calendar', 'conn-work')
    store.grant_readonly(alice_work, inventory())
    assert store.get_active(E.ConsentScope('bob', 'calendar', 'conn-work')) is None
    assert store.get_active(E.ConsentScope('alice', 'calendar', 'conn-personal')) is None
    assert store.get_active(E.ConsentScope('alice', 'other-app', 'conn-work')) is None
    # Listing filters work.
    assert len(store.list_active(user_id='alice')) == 1
    assert len(store.list_active(user_id='bob')) == 0


def test_refreshing_grant_supersedes_previous_version():
    store = E.ConsentStore()
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    g1 = store.grant_readonly(scope, inventory())
    g2 = store.grant_readonly(scope, inventory(), source='user_confirmation')
    assert g1.id != g2.id
    assert g1.status == 'superseded'
    assert g2.version == 2 and g2.status == 'active'
    assert store.get_active(scope).id == g2.id


# ---------------------------------------------------------------------------
# Audit contract
# ---------------------------------------------------------------------------


def test_audit_events_have_no_argument_payload():
    audit = E.InMemoryAuditLog()
    authority = E.ConsentAuthority(audit=audit)
    scope = E.ConsentScope('alice', 'calendar', 'conn-work')
    authority.evaluate(make_request(arguments={'start': 't', 'end': 't2', 'password': 'p'}), inventory())
    authority.grant_readonly(scope, inventory())
    authority.revoke(scope)
    blob = json.dumps(audit.dicts(), ensure_ascii=False)
    assert "'password'" not in blob and '"password"' not in blob
    assert 'arguments' not in blob
    for event in audit.dicts():
        assert 'arguments' not in event and 'parameters' not in event
        assert event['user_id'] == 'alice'
        assert event['app_id'] == 'calendar'
        assert event['connection_id'] == 'conn-work'


def test_grant_snapshot_contains_only_read_tools():
    snapshot = E.build_readonly_snapshot(inventory())
    assert set(snapshot) == {'list_events', 'search_events'}
    assert all(t.classification == 'read' for t in snapshot.values())
