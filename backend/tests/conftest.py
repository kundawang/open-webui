"""Pytest configuration for backend unit tests.

The retrieval modules import open_webui.config, which reads environment
variables at import time and initialises a database. Tests point the data
directory at a temporary location and use the slim profile so no heavy
optional dependencies are required.
"""

import os
import tempfile

_TEST_DATA_DIR = os.path.join(tempfile.mkdtemp(prefix='openwebui-test-'), 'data')
os.makedirs(_TEST_DATA_DIR, exist_ok=True)

os.environ.setdefault('USE_SLIM_DOCKER', 'true')
os.environ.setdefault('DATA_DIR', _TEST_DATA_DIR)
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR}/webui.db')
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-not-for-production-use-only')
os.environ.setdefault('ENABLE_OLLAMA_API', 'false')
os.environ.setdefault('ENABLE_OPENAI_API', 'false')
