import os
import tempfile

# Point the deployment at a throwaway database before any application import reads DATABASE_URL.
_TEST_DATA_DIR = tempfile.mkdtemp(prefix='open-webui-video-env-tests-')
os.environ.setdefault('DATA_DIR', _TEST_DATA_DIR)
os.environ.setdefault('DATABASE_URL', f'sqlite+aiosqlite:///{_TEST_DATA_DIR}/webui.db')
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-not-used-in-production')
# The app's Alembic upgrade is async-only and runs on import of open_webui.config; tests create
# the tables from the SQLAlchemy metadata instead.
os.environ['ENABLE_DB_MIGRATIONS'] = 'false'

import pytest_asyncio  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402


@pytest_asyncio.fixture(scope='session', autouse=True)
async def _create_schema():
    import importlib
    import pkgutil

    # Import every model so all tables and their foreign keys are registered.
    import open_webui.models as models_pkg
    from open_webui.internal.db import ASYNC_SQLALCHEMY_DATABASE_URL, Base

    for module_info in pkgutil.iter_modules(models_pkg.__path__):
        importlib.import_module(f'open_webui.models.{module_info.name}')

    engine = create_async_engine(ASYNC_SQLALCHEMY_DATABASE_URL)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()
    yield
