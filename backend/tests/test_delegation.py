"""Tests for the restricted inference delegation feature.

The authoritative end-to-end scenario (two assistants, two users, two fake
providers, identity + billing + revocation checks) lives in
``scripts/verify_delegation.py`` and is executed as a subprocess here so it
runs against a real event loop, real HTTP fake providers and a temporary
SQLite database exactly as a deployment would.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / 'backend'
VERIFY_SCRIPT = REPO_ROOT / 'scripts' / 'verify_delegation.py'

# Allow ``import open_webui`` when pytest is launched from the repository root
# without the backend directory on PYTHONPATH.
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def test_seal_open_roundtrip_and_mask() -> None:
    from open_webui.delegation.crypto import mask_secret, open_secret, seal_secret

    secret = 'sk-fund-alpha-7f3a9c21e8b4'
    sealed = seal_secret(secret)
    assert sealed.startswith('v1.')
    assert secret not in sealed
    assert open_secret(sealed) == secret
    assert mask_secret(secret) == 'sk-****e8b4'
    assert mask_secret('short') == '****'


def test_sealed_token_is_tamper_evident() -> None:
    from open_webui.delegation.crypto import open_secret, seal_secret

    sealed = seal_secret('sk-secret-value')
    tampered = sealed[:-4] + ('AAAA' if not sealed.endswith('AAAA') else 'BBBB')
    with pytest.raises(ValueError):
        open_secret(tampered)


def test_delegation_package_exports() -> None:
    from open_webui.delegation import (
        STATUS_APPROVED,
        STATUS_REVOKED,
        TERMINAL_RUN_STATUSES,
        DelegationRun,
    )

    assert STATUS_APPROVED == 'approved'
    assert STATUS_REVOKED == 'revoked'
    assert {'succeeded', 'failed', 'cancelled'} <= set(TERMINAL_RUN_STATUSES)
    assert DelegationRun.__tablename__ == 'delegation_run'


def test_end_to_end_verification_script() -> None:
    """Run the full end-to-end scenario and require a zero exit code."""
    assert VERIFY_SCRIPT.exists(), f'missing verification script: {VERIFY_SCRIPT}'
    env = dict(os.environ)
    env.setdefault('WEBUI_SECRET_KEY', 'pytest-delegation-verify-secret')
    # The script inserts backend/ on sys.path itself; keep PYTHONPATH clean.
    env.pop('PYTHONPATH', None)
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or '')[-6000:] + '\n--- STDERR ---\n' + (proc.stderr or '')[-6000:]
        pytest.fail(f'verify_delegation.py exited {proc.returncode}\n{tail}')
    assert 'CHECKS:' in proc.stdout and '0 failed' in proc.stdout, proc.stdout[-4000:]
