"""Pytest bootstrap for the backend test suite.

The backend package lives under ``backend/`` while pytest may be launched
from the repository root or from ``backend/``.  Make ``backend`` importable
and provide a throwaway secret key so importing ``open_webui.env`` does not
trigger its production-only ``WEBUI_SECRET_KEY`` guard during tests.
"""

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault('WEBUI_SECRET_KEY', 'pytest-test-secret-key-not-for-production')
