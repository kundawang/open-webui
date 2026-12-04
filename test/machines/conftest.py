"""Pytest bootstrap for the visible-terminal tests.

Imports the stub loader before pytest touches any production package, and — when
``pytest-asyncio`` (a declared project dependency) is absent — runs coroutine tests under
a local event loop so the suite needs no extra plugins.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Install lightweight dependency stubs and load the module under test before any
# production package import can pull in the unavailable runtime.
import _stubs  # noqa: F401,E402


def _has_pytest_asyncio() -> bool:
    return importlib.util.find_spec('pytest_asyncio') is not None


def pytest_configure(config):
    config.addinivalue_line('markers', 'asyncio: coroutine test driven by the local runner')


if not _has_pytest_asyncio():

    def pytest_collection_modifyitems(config, items):
        for item in items:
            if not inspect.iscoroutinefunction(item.obj):
                continue
            coro = item.obj

            def runner(*args, _coro=coro, **kwargs):
                return asyncio.run(_coro(*args, **kwargs))

            runner.__name__ = getattr(coro, '__name__', 'async_test')
            item.obj = runner
