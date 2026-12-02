"""Test harness that loads the real application modules without the full
dependency tree.

``open_webui.utils.tools`` pulls in databases, FastAPI routers and a long
list of optional integrations that are not needed to exercise argument
validation. We stub those imports in ``sys.modules`` before importing the
real modules, so the code under test is the production code itself rather
than a copy.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

UTILS_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = UTILS_DIR.parents[1]


def _ensure_package(dotted_name: str) -> types.ModuleType:
    module = sys.modules.get(dotted_name)
    if module is None:
        module = types.ModuleType(dotted_name)
        module.__path__ = []  # mark as package
        sys.modules[dotted_name] = module
    return module


def _stub_module(dotted_name: str, **attrs) -> types.ModuleType:
    """Create a stub module; unknown attributes resolve to a harmless callable.

    Validation never reaches the stubbed integrations, so anything the
    production module imports at load time can be a generic placeholder.
    """

    def __getattr__(name):
        if name in attrs:
            return attrs[name]
        placeholder = lambda *args, **kwargs: None  # noqa: E731
        placeholder.__name__ = name
        return placeholder

    module = types.ModuleType(dotted_name)
    module.__getattr__ = __getattr__
    for name, value in attrs.items():
        setattr(module, name, value)
    sys.modules[dotted_name] = module
    return module


def _load_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_stubs() -> None:
    # Package chain for open_webui.utils.*
    for package in ('open_webui', 'open_webui.utils'):
        _ensure_package(package)

    # Third-party / internal imports used at module load time by tools.py.
    _stub_module('aiohttp')
    _stub_module('yaml')

    fastapi = _stub_module('fastapi')

    class _HTTPException(Exception):
        def __init__(self, status_code=None, detail=None, *args, **kwargs):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class _Request:
        pass

    fastapi.HTTPException = _HTTPException
    fastapi.Request = _Request

    _ensure_package('langchain_core')
    langchain_utils = _ensure_package('langchain_core.utils')
    function_calling = _stub_module('langchain_core.utils.function_calling')
    function_calling.convert_to_openai_function = lambda model: {
        'name': getattr(model, '__name__', 'tool'),
        'description': '',
        'parameters': model.model_json_schema(),
    }
    langchain_utils.function_calling = function_calling

    # open_webui internal modules imported by tools.py — none are exercised
    # by the validation path, so empty stubs are sufficient.
    _stub_module('open_webui.utils.machines', is_machine_ref=lambda value: False)
    _stub_module('open_webui.config', BYPASS_ADMIN_ACCESS_CONTROL=False)
    _stub_module(
        'open_webui.env',
        AIOHTTP_CLIENT_ALLOW_REDIRECTS=False,
        AIOHTTP_CLIENT_SESSION_SSL=False,
        AIOHTTP_CLIENT_SESSION_TOOL_SERVER_SSL=False,
        AIOHTTP_CLIENT_TIMEOUT=300,
        AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER=300,
        AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER_DATA=300,
        ENABLE_FORWARD_USER_INFO_HEADERS=False,
        ENABLE_TOOL_SERVERS=False,
        ENABLE_TOOLS=True,
        FORWARD_SESSION_INFO_HEADER_CHAT_ID='',
        FORWARD_SESSION_INFO_HEADER_MESSAGE_ID='',
        REDIS_KEY_PREFIX='',
    )
    _stub_module('open_webui.models.access_grants', AccessGrants=object())
    _stub_module('open_webui.models.config', Config=object())
    _stub_module('open_webui.models.groups', Groups=object())
    _stub_module('open_webui.models.tools', Tools=object())
    _stub_module('open_webui.models.users', UserModel=object())

    tools_pkg = _ensure_package('open_webui.tools')
    builtin_names = [
        'add_memory',
        'ask_user',
        'calculate_timestamp',
        'create_automation',
        'create_calendar_event',
        'create_tasks',
        'create_tool',
        'delegate_task',
        'delete_automation',
        'delete_calendar_event',
        'delete_memory',
        'display_file',
        'edit_image',
        'execute_code',
        'fetch_url',
        'generate_image',
        'generate_video',
        'get_current_timestamp',
        'grep_chat_files',
        'grep_knowledge_files',
        'kb_exec',
        'list_automations',
        'list_chat_files',
        'list_knowledge',
        'list_knowledge_bases',
        'list_memories',
        'list_memory_paths',
        'notify',
        'query_chat_files',
        'query_knowledge_bases',
        'query_knowledge_files',
        'read_memory_path',
        'replace_memory_content',
        'replace_note_content',
        'render_visualization',
        'search_calendar_events',
        'search_channel_messages',
        'search_channels',
        'search_chats',
        'search_knowledge_bases',
        'search_knowledge_files',
        'search_memories',
        'search_notes',
        'search_users',
        'search_web',
        'send_message',
        'timer',
        'toggle_automation',
        'update_automation',
        'update_calendar_event',
        'update_memory',
        'update_task',
        'view_channel_message',
        'view_channel_thread',
        'view_chat',
        'view_file',
        'view_knowledge_file',
        'view_note',
        'view_skill',
        'read_skill_file',
        'grep_skill_files',
        'create_skill',
        'update_skill_files',
        'write_note',
    ]
    _stub_module('open_webui.tools.builtin', **{name: lambda *a, **k: None for name in builtin_names})
    _stub_module('open_webui.tools.visualizations', DEFAULT_VISUALIZATION_PROMPT_TEMPLATE='')
    tools_pkg.builtin = sys.modules['open_webui.tools.builtin']

    _stub_module('open_webui.utils.access_control', has_access=None, has_connection_access=None, has_permission=None)
    _stub_module('open_webui.utils.chat_id', is_saved_chat_id=None, is_temporary_chat_id=None)
    _stub_module(
        'open_webui.utils.headers',
        bearer_auth_header=None,
        get_custom_headers=None,
        include_user_info_headers=None,
        normalize_bearer_token=None,
    )

    json_codec = _stub_module('open_webui.utils.json_codec')

    class _JSONDecodeError(ValueError):
        pass

    class _JSONCodec:
        JSONDecodeError = _JSONDecodeError

        @staticmethod
        def dumps(value, **kwargs):
            import json

            return json.dumps(value, **kwargs)

        @staticmethod
        def loads(value, **kwargs):
            import json

            return json.loads(value, **kwargs)

    json_codec.JSONCodec = _JSONCodec

    mcp_pkg = _ensure_package('open_webui.utils.mcp')
    mcp_client = _stub_module('open_webui.utils.mcp.client', MCPClient=object(), OAuthTokenAuth=object())
    mcp_pkg.client = mcp_client
    _stub_module('open_webui.utils.misc', is_string_allowed=lambda *a, **k: True)
    _stub_module('open_webui.utils.oauth', get_system_oauth_token=None)
    _stub_module(
        'open_webui.utils.plugin',
        get_tool_contents_cache=None,
        get_tools_cache=None,
        load_tool_module_by_id=None,
        set_tool_module_in_cache=None,
    )
    _stub_module('open_webui.utils.tether', RelayInterrupted=Exception, get_tether_connections=None)
    _stub_module('open_webui.utils.voice_avatar', avatar_animation_tools=None)


_install_stubs()

# Load the real production modules by file path.
tool_parameters = _load_from_path('open_webui.utils.tool_parameters', UTILS_DIR / 'tool_parameters.py')
tools_module = _load_from_path('open_webui.utils.tools', UTILS_DIR / 'tools.py')
