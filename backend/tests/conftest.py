"""Pytest setup for the Open WebUI backend regression tests.

Environment variables that ``open_webui`` reads at import time are set here
before any ``open_webui`` module is imported:

* ``WEBUI_SECRET_KEY`` is mandatory when auth is enabled.
* ``ENABLE_DB_MIGRATIONS=false`` keeps config import from running Alembic;
  the tests create the schema themselves on a disposable SQLite file.
* ``DATABASE_URL`` points at a per-session temporary database so the real
  async engine / model layer is exercised without touching a real data dir.
"""

import os
import sys
import tempfile
from pathlib import Path

# Allow ``import open_webui`` regardless of the directory pytest is launched
# from (the package lives under ``backend/`` and is not always installed).
_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-0123456789abcdef')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-pytest-'))
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
# sqlite:/// + absolute path -> sqlite:////<abs path> for the sync driver;
# open_webui.internal.db rewrites the scheme to sqlite+aiosqlite.
os.environ['DATABASE_URL'] = f'sqlite:///{_TEST_DATA_DIR / "test.db"}'
