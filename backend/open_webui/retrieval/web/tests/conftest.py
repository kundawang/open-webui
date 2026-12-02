"""Pytest fixtures for the multi-engine search unit tests.

The production package pulls in a large dependency tree (FastAPI app,
database drivers, ...) through ``open_webui/__init__.py`` and
``open_webui.env``.  The code under test — URL normalization, result
merging, permission filtering and parallel orchestration — only needs
``pydantic`` and the standard library.  The lightweight stubs registered
here satisfy the handful of symbols imported by
``open_webui.retrieval.web.main`` and ``...multi`` without loading the
rest of the application, while the modules under test themselves are
still imported from their real source files.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[4]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def _install_stubs() -> None:
    # open_webui package itself: replace the CLI-heavy __init__ with an
    # empty namespace so importing submodules never runs typer/uvicorn.
    package = types.ModuleType('open_webui')
    package.__path__ = [str(BACKEND / 'open_webui')]
    sys.modules['open_webui'] = package

    env = types.ModuleType('open_webui.env')
    env.AIOHTTP_CLIENT_SESSION_SSL = True
    env.SEARXNG_CLIENT_CERT_FILE = None
    env.SEARXNG_CLIENT_KEY_FILE = None
    sys.modules['open_webui.env'] = env

    utils_pkg = types.ModuleType('open_webui.utils')
    utils_pkg.__path__ = [str(BACKEND / 'open_webui' / 'utils')]
    sys.modules['open_webui.utils'] = utils_pkg

    session_pool = types.ModuleType('open_webui.utils.session_pool')

    async def _unavailable_session():  # pragma: no cover - must not be called
        raise RuntimeError('network access is not available in unit tests')

    session_pool.get_session = _unavailable_session
    sys.modules['open_webui.utils.session_pool'] = session_pool

    misc = types.ModuleType('open_webui.utils.misc')
    misc.as_network = lambda entry: None
    misc.get_allow_block_lists = lambda filter_list: ([], [])
    misc.is_host_allowed = lambda hostnames, filter_list: True
    sys.modules['open_webui.utils.misc'] = misc

    web_pkg = types.ModuleType('open_webui.retrieval.web')
    web_pkg.__path__ = [str(BACKEND / 'open_webui' / 'retrieval' / 'web')]
    sys.modules['open_webui.retrieval.web'] = web_pkg

    retrieval_pkg = types.ModuleType('open_webui.retrieval')
    retrieval_pkg.__path__ = [str(BACKEND / 'open_webui' / 'retrieval')]
    sys.modules['open_webui.retrieval'] = retrieval_pkg

    web_utils = types.ModuleType('open_webui.retrieval.web.utils')

    def _unavailable_resolve(hostname):  # pragma: no cover
        raise RuntimeError('DNS resolution is not available in unit tests')

    web_utils.resolve_hostname = _unavailable_resolve
    sys.modules['open_webui.retrieval.web.utils'] = web_utils


_install_stubs()


@pytest.fixture
def user_factory():
    """Build lightweight user objects matching the attributes used in checks."""

    def _make(user_id: str = 'user-1', role: str = 'user'):
        return types.SimpleNamespace(id=user_id, role=role)

    return _make
