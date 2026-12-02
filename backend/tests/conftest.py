"""Pytest fixtures for authentication session-lifecycle tests.

Each test gets an isolated file-backed SQLite database (in-memory SQLite shares
poorly across the app's short-lived async sessions), migrations are disabled,
and the controllable clock is reset between tests.
"""

from __future__ import annotations

import os
import tempfile

import pytest

# Environment must be configured before importing any open_webui module:
# config.py runs migrations at import time and env.py requires a secret.
_TMP_DB_DIR = tempfile.mkdtemp(prefix='owui-auth-tests-')
_TMP_DB_PATH = os.path.join(_TMP_DB_DIR, 'test.db')
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TMP_DB_PATH}')
os.environ.setdefault('WEBUI_SECRET_KEY', 'unit-test-secret-key-0123456789abcdef')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'False')
os.environ.setdefault('WEBUI_AUTH', 'True')

# Import every model module so all tables register on the shared metadata.
import importlib  # noqa: E402
import pathlib  # noqa: E402

from open_webui.internal.db import AsyncSessionLocal, async_engine  # noqa: E402
from open_webui.models.auths import Auth  # noqa: E402
from open_webui.utils import session_clock  # noqa: E402

for _path in pathlib.Path(__file__).parent.parent.joinpath('open_webui', 'models').glob('*.py'):
    if _path.stem != '__init__':
        importlib.import_module(f'open_webui.models.{_path.stem}')


@pytest.fixture(autouse=True)
def reset_clock():
    session_clock.reset()
    yield
    session_clock.reset()


@pytest.fixture
def frozen_clock():
    """Freeze the clock at a modern epoch for the whole test, including ASGI
    requests, and return the mutable controller for advance/reset."""
    session_clock.freeze(1_800_000_000.0)  # 2027-01-14T21:20:00Z
    yield session_clock
    session_clock.reset()


@pytest.fixture(autouse=True)
async def database(reset_clock):
    async with async_engine.begin() as conn:
        await conn.run_sync(Auth.metadata.create_all)
    yield
    async with async_engine.begin() as conn:
        await conn.run_sync(Auth.metadata.drop_all)


@pytest.fixture
async def db_session():
    async with AsyncSessionLocal() as session:
        yield session
