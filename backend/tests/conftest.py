"""Pytest setup for the knowledge-file persistent-job suite (uid510).

Environment variables that ``open_webui`` reads at import time are set before
any ``open_webui`` module is imported. Each session gets a fresh temp DATA_DIR
and SQLite file; schema is created with ``Base.metadata.create_all`` (the
suite runs with ENABLE_DB_MIGRATIONS=false, like the sibling verification
suites).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

_TEST_WORK = Path(tempfile.mkdtemp(prefix='owui-knowledge-jobs-uid510-'))
_TEST_DATA_DIR = _TEST_WORK / 'data'
_TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-knowledge-jobs-uid510')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_TEST_DATA_DIR))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_WORK / "knowledge_jobs.db"}')

# External parser recipe defaults; individual tests override the parser URL via
# the Config table and timing knobs via monkeypatch.
os.environ.setdefault('CONTENT_EXTRACTION_ENGINE', 'external')
os.environ.setdefault('EXTERNAL_DOCUMENT_LOADER_API_KEY', 'test-parser-key')
os.environ.setdefault('EXTERNAL_DOCUMENT_LOADER_TIMEOUT', '1')

# Fast, deterministic worker timing for tests.
os.environ.setdefault('KNOWLEDGE_JOB_ENABLED', 'true')
os.environ.setdefault('KNOWLEDGE_JOB_POLL_INTERVAL', '0.05')
os.environ.setdefault('KNOWLEDGE_JOB_LEASE_SECONDS', '10')
os.environ.setdefault('KNOWLEDGE_JOB_MAX_ATTEMPTS', '2')
os.environ.setdefault('KNOWLEDGE_JOB_BACKOFF_BASE', '0.05')
os.environ.setdefault('KNOWLEDGE_JOB_CONCURRENCY', '2')

# The host shell exports a proxy whose NO_PROXY wildcard some stacks miss.
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'

import httpx  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402

from open_webui.internal.db import Base, async_engine  # noqa: E402
from open_webui.utils.knowledge_jobs import knowledge_job_manager  # noqa: E402
from tests._knowledge_mock_parser import fake_embedding  # noqa: E402


@pytest_asyncio.fixture
async def db_schema():
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


@pytest_asyncio.fixture
async def client(db_schema, monkeypatch):
    """ASGI test client with deterministic embeddings and a stopped manager
    between tests (each test starts its own manager generation)."""
    import open_webui.routers.retrieval as retrieval_module

    monkeypatch.setattr(
        retrieval_module,
        'get_embedding_function',
        lambda *args, **kwargs: fake_embedding(),
    )

    from open_webui.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver', timeout=60) as http:
        yield http

    await knowledge_job_manager.stop(release_leases=False)


@pytest.fixture
def fake_embed_patch(monkeypatch):
    import open_webui.routers.retrieval as retrieval_module

    monkeypatch.setattr(
        retrieval_module,
        'get_embedding_function',
        lambda *args, **kwargs: fake_embedding(),
    )
    yield


async def signup_admin(http: httpx.AsyncClient, email: str = 'admin-kj@example.com') -> dict[str, str]:
    response = await http.post(
        '/api/v1/auths/signup',
        json={'name': 'KJ Admin', 'email': email, 'password': 'password-123'},
    )
    assert response.status_code == 200, response.text
    token = response.json()['token']
    return {'Authorization': f'Bearer {token}'}


async def create_knowledge(http: httpx.AsyncClient, headers: dict, name: str) -> str:
    response = await http.post(
        '/api/v1/knowledge/create',
        headers=headers,
        json={'name': name, 'description': f'KB for {name}'},
    )
    assert response.status_code == 200, response.text
    return response.json()['id']


async def upload_knowledge_file(
    http: httpx.AsyncClient,
    headers: dict,
    knowledge_id: str,
    filename: str,
    content: bytes,
    content_type: str = 'text/plain',
    extra_metadata: dict | None = None,
) -> dict:
    import json

    metadata = {'knowledge_id': knowledge_id}
    if extra_metadata:
        metadata.update(extra_metadata)
    response = await http.post(
        '/api/v1/files/',
        headers=headers,
        files={'file': (filename, content, content_type)},
        data={'metadata': json.dumps(metadata)},
    )
    assert response.status_code == 200, response.text
    return response.json()
