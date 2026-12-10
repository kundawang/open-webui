"""Test bootstrap: stub the heavy backend dependency tree.

The Brave LLM Context module only needs ``open_webui.retrieval.web.main``
(SearchResult + get_filtered_results). Importing the real package pulls in
fastapi/sqlalchemy/aiohttp/langchain and the whole config layer, so this
conftest installs lightweight stand-ins before the test module imports
anything from ``open_webui``. The real backend remains untouched.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

# The real open_webui/__init__.py imports typer/uvicorn at package import time.
# Replace it with an empty package while keeping submodule imports functional.
open_webui_stub = types.ModuleType('open_webui')
open_webui_stub.__path__ = [  # type: ignore[attr-defined]
    # Point the namespace back at the real source tree.
    __import__('pathlib').Path(__file__).resolve().parents[1]
    / 'backend'
    / 'open_webui'
]
sys.modules['open_webui'] = open_webui_stub

retrieval_stub = types.ModuleType('open_webui.retrieval')
retrieval_stub.__path__ = [str(open_webui_stub.__path__[0] / 'retrieval')]  # type: ignore[attr-defined]
sys.modules['open_webui.retrieval'] = retrieval_stub

web_stub = types.ModuleType('open_webui.retrieval.web')
web_stub.__path__ = [str(open_webui_stub.__path__[0] / 'retrieval' / 'web')]  # type: ignore[attr-defined]
sys.modules['open_webui.retrieval.web'] = web_stub

utils_pkg = types.ModuleType('open_webui.utils')
utils_pkg.__path__ = [str(open_webui_stub.__path__[0] / 'utils')]  # type: ignore[attr-defined]
sys.modules['open_webui.utils'] = utils_pkg

# Minimal, faithful versions of the helpers the real main.py depends on.
# Domain matching follows the real label-boundary semantics (parent domain
# matches subdomains); address/CIDR entries are not needed by these tests.
misc_stub = types.ModuleType('open_webui.utils.misc')


def _as_network(pattern):
    import ipaddress

    try:
        return ipaddress.ip_network((pattern or '').strip().lower().rstrip('.'), strict=False)
    except ValueError:
        return None


def _get_allow_block_lists(filter_list):
    allow_list, block_list = [], []
    for raw in filter_list or []:
        entry = (raw or '').strip().lower().rstrip('.')
        blocked = entry.startswith('!')
        if blocked:
            entry = entry[1:].strip()
        if not entry:
            continue
        (block_list if blocked else allow_list).append(entry)
    return allow_list, block_list


def _host_matches(host, pattern):
    host = (host or '').strip().lower().rstrip('.')
    return host == pattern or host.endswith('.' + pattern)


def _is_host_allowed(hosts, filter_list):
    if not filter_list:
        return True
    allow_list, block_list = _get_allow_block_lists(filter_list)
    host_list = [hosts] if isinstance(hosts, str) else list(hosts or [])
    if allow_list and not any(
        _host_matches(h, allowed) for h in host_list for allowed in allow_list
    ):
        return False
    if any(_host_matches(h, blocked) for h in host_list for blocked in block_list):
        return False
    return True


misc_stub.as_network = _as_network
misc_stub.get_allow_block_lists = _get_allow_block_lists
misc_stub.is_host_allowed = _is_host_allowed
sys.modules['open_webui.utils.misc'] = misc_stub

# retrieval/web/utils.py has a heavy import surface; nothing from it is used on
# the filtering path exercised here, so a pure mock is sufficient.
web_utils_stub = MagicMock()
sys.modules['open_webui.retrieval.web.utils'] = web_utils_stub
