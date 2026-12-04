"""Pytest setup for the MCP App restricted-trust suite (uid526).

The backend package is imported straight from the source tree (``backend/``),
and the environment variables ``open_webui`` reads at import time are set before
any ``open_webui`` module is imported. The HTTP tests drive the real
``tools.router`` through ``httpx.ASGITransport`` (same event loop as the tests)
with the MCP connection layer faked and a fresh local SQLite file.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='owui-mcp-app-trust-uid526-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-mcp-app-trust-uid526')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "mcp_app_trust_uid526.db"}')

# Loopback must bypass any host proxy for the local/fake transport checks.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)
