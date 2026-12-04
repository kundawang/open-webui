"""Pytest setup for the external-knowledge rerank suite (uid506).

The backend package is imported straight from the source tree (``backend/``),
and the environment variables ``open_webui`` reads at import time are set
before any ``open_webui`` module is imported. The direct retrieval tests need
no database; the permission/integration test uses a fresh local SQLite file
with all tables created by the ``db`` fixture.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='owui-external-rerank-uid506-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-external-rerank-uid506')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "external_rerank_uid506.db"}')

# The host shell exports an HTTP proxy whose NO_PROXY wildcard some stacks miss;
# loopback must bypass it for the local reranker-timeout scenario.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)
