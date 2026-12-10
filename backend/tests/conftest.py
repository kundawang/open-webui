"""Pytest setup for the task output contract verification suite.

The backend package is imported straight from the source tree (``backend/``).
Environment variables that ``open_webui`` reads at import time are pinned to an
isolated temp data dir before any ``open_webui`` module is imported. The contract
module itself is stdlib-only; the delegation/router tests additionally exercise
the real ``open_webui.utils.task`` and (when dependencies are present) router
helpers.
"""

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-task-contract-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-task-contract-uid504')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "test.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
