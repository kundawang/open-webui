"""Pytest setup for the validated cancellation-reason feature.

The backend package is imported straight from the source tree (``backend/``).
Environment variables that ``open_webui`` reads at import time are pinned to
an isolated sqlite/temp data dir before any ``open_webui`` module is imported.

The suite exercises the real task registry, the real Pipe injection path in
``open_webui.functions`` and the real stop endpoint functions (mounted on a
small FastAPI app and driven through ``httpx.ASGITransport`` so every call
runs in the same event loop as the tracked tasks). No Redis, no external
services and no browser are required.
"""

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-cancel-reason-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-cancel-reason-496')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "test.db"}')
# The host shell exports a proxy whose NO_PROXY matching some stacks miss.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
