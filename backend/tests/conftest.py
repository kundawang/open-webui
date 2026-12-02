"""Pytest setup for the built-in note page-tree tool verification suite.

The backend package is imported straight from the source tree (``backend/``),
and environment variables ``open_webui`` reads at import time are set before
any ``open_webui`` module is imported. The suite uses a fresh local SQLite
file and the real model/tool layers (no HTTP server, no mocks of the notes
chain apart from socket broadcast helpers).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='owui-notes-pages-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-notes-pages-uid434')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "notes_pages.db"}')

# The host shell exports an HTTP proxy whose NO_PROXY wildcard some stacks miss;
# loopback bypass is pinned for any local checks.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)
