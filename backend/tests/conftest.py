"""Pytest setup for the queue-aware follow-up skip suite.

The backend package is imported straight from the source tree (``backend/``)
and the environment variables ``open_webui`` reads at import time are pinned
before any ``open_webui`` module is imported.  The handler tests drive
``background_tasks_handler`` with every external collaborator monkeypatched,
so no database, redis or network is required.
"""

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-follow-up-queue-455')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-follow-up-queue-'))
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "test.db"}')

os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
