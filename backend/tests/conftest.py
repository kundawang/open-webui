"""Pytest setup for the ComfyUI BOOL-switch verification suite.

The backend package is imported straight from the source tree (``backend/``),
and environment variables ``open_webui`` reads at import time are set before
any ``open_webui`` module is imported.

The suite talks only to a localhost mock ComfyUI server. The host shell exports
an HTTP proxy whose NO_PROXY wildcard matching some stacks miss, so loopback
bypass is pinned (and proxy variables cleared) for the test process.
"""

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-comfyui-bool-417')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-comfy-bool-'))
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "test.db"}')

# Pin loopback bypass for the mock ComfyUI server; the ambient proxy's wildcard
# no_proxy is not matched by every HTTP stack.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
