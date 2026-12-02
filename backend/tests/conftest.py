"""Pytest configuration for the UID-352 auto web-citation acceptance tests.

Makes ``backend/`` importable without installing the package and pins the
environment variables the Open WebUI import chain requires. The tests use the
real application modules and a stdlib local HTTP server; no external services
are contacted.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-uid352-web-citation')
# Slim mode keeps optional heavy stacks from being required at import time.
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
# The acceptance tests drive the retrieval/chat boundary directly; never call
# real Ollama/OpenAI endpoints.
os.environ.setdefault('ENABLE_OLLAMA_API', 'false')
os.environ.setdefault('ENABLE_OPENAI_API', 'false')
# Loopback acceptance servers must be reached directly.
os.environ.setdefault('no_proxy', '127.0.0.1,localhost,::1')
os.environ.setdefault('NO_PROXY', '127.0.0.1,localhost,::1')
