"""Pytest setup for the external Qdrant hybrid retrieval verification suite.

The backend package is imported straight from the source tree (``backend/``).
Environment variables that ``open_webui`` reads at import time are pinned to an
isolated sqlite/temp data dir before any ``open_webui`` module is imported.

These tests exercise the real ``open_webui.retrieval.external`` Qdrant path with a
fixed two-route fake Qdrant client (dense + BM25 sparse) and one sparse-timeout
scenario. No Qdrant server, embedding model or database is required.
"""

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='open-webui-qdrant-hybrid-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-qdrant-hybrid-uid501')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
# The local venv installs requirements-slim.txt, which omits Azure/GCS storage SDKs;
# storage.provider gates those imports behind the same flag the slim image uses.
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR / "test.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
