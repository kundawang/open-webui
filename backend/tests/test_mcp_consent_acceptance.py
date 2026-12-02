"""Pytest wrapper around the simulated two-user mixed-flow acceptance harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ACCEPTANCE_PATH = TESTS_DIR / 'acceptance_mcp_consent.py'


def _load_acceptance():
    try:
        import acceptance_mcp_consent as acc  # type: ignore

        return acc
    except Exception:
        spec = importlib.util.spec_from_file_location('acceptance_mcp_consent_pytest', ACCEPTANCE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module


acc = _load_acceptance()


def test_acceptance_simulation_all_checks_pass():
    report = acc.run_acceptance(write_artifacts=True)
    failed = [c for c in report['checks'] if not c['ok']]
    assert report['ok'], '; '.join(f'{c["name"]}: {c["detail"]}' for c in failed)


def test_confirmation_counts_match_spec():
    report = acc.run_acceptance(write_artifacts=False)
    s = report['summary']
    assert s['total_confirmation_prompts'] == 13
    assert s['prompts_by_user'] == {'alice': 10, 'bob': 3}
    assert s['schedule_read_streak'] == {
        'calls': 5,
        'confirmations_without_grant': 5,
        'confirmations_with_grant': 1,
        'repeated_reads_auto_allowed': 4,
    }
    assert s['prompts_by_reason'] == {
        'not_authorized': 3,
        'write_tool': 4,
        'parameter_risk': 1,
        'unknown_tool': 1,
        'session_mismatch': 1,
        'grant_revoked': 1,
        'scope_changed': 2,
    }
    # No sensitive parameter value in any audit event.
    import json

    blob = json.dumps(report['audit_events'], ensure_ascii=False)
    assert acc.SECRET_VALUE not in blob
