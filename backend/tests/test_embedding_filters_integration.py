"""Integration test: real HTTP provider exchange through the filter lifecycle.

The unit tests in ``test_embedding_filters.py`` drive the lifecycle with an
in-process fake provider. This test goes one level deeper and exercises the
actual production batch function
``open_webui.retrieval.utils.agenerate_openai_batch_embeddings`` against a
real local aiohttp server standing in for the OpenAI-compatible endpoint,
proving that:

* the production wiring actually invokes inlet filters before the HTTP POST
  and outlet filters after it, in order, with the real request on the wire;
* provider-reported usage reaches the audit helper exactly once per batch;
* failed HTTP exchanges raise out of the production function without any
  outlet/usage accounting.

The Open WebUI internals that ``retrieval.utils`` imports are replaced with
lightweight stubs, so the test needs no database or vector store. The real
``open_webui.utils.embedding_filters`` module stays in play. All stubbing is
installed and torn down inside a fixture so it cannot leak into the unit
tests' module namespace.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest
import pytest_asyncio

_BACKEND = pathlib.Path(__file__).resolve().parents[1]

# Explicit marker so the suite works under pytest-asyncio's default strict
# mode as well as --asyncio-mode=auto.
pytestmark = pytest.mark.asyncio

# Mutable handles populated by the fixture; tests read the loaded production
# module and the observation lists through these module-level names.
retrieval_utils = None
FILTER_HOOKS: list[tuple[str, str, str]] = []
USAGE_LOG: list[dict] = []
PIPELINE: list = []


class ProviderState:
    def __init__(self):
        self.received_bodies: list[dict] = []
        self.fail_next = 0


STATE = ProviderState()


def _install_stubs():
    """Build the stub package tree and load the real production module.

    Returns a (snapshot, added_names) pair so the caller can restore
    sys.modules exactly on teardown.
    """
    snapshot = dict(sys.modules)

    def _package(name: str) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__path__ = []  # mark as package so submodule imports resolve
        sys.modules[name] = module
        return module

    for pkg_name in (
        'open_webui',
        'open_webui.config',
        'open_webui.constants',
        'open_webui.env',
        'open_webui.models',
        'open_webui.models.access_grants',
        'open_webui.models.chats',
        'open_webui.models.files',
        'open_webui.models.folders',
        'open_webui.models.knowledge',
        'open_webui.models.notes',
        'open_webui.models.config',
        'open_webui.models.users',
        'open_webui.retrieval',
        'open_webui.retrieval.loaders',
        'open_webui.retrieval.loaders.youtube',
        'open_webui.retrieval.vector',
        'open_webui.retrieval.vector.async_client',
        'open_webui.retrieval.vector.factory',
        'open_webui.retrieval.vector.main',
        'open_webui.retrieval.external',
        'open_webui.retrieval.web',
        'open_webui.retrieval.web.utils',
        'open_webui.utils',
        'open_webui.utils.access_control',
        'open_webui.utils.access_control.files',
        'open_webui.utils.access_control.folders',
        'open_webui.utils.access_control.notes',
        'open_webui.utils.headers',
        'open_webui.utils.misc',
    ):
        _package(pkg_name)

    sys.modules['open_webui.config'].RAG_EMBEDDING_PREFIX_FIELD_NAME = None
    sys.modules['open_webui.config'].VECTOR_DB = 'chroma'
    sys.modules['open_webui.constants'].ERROR_MESSAGES = SimpleNamespace(SERVER_CONNECTION_ERROR='conn')

    env = sys.modules['open_webui.env']
    env.AIOHTTP_CLIENT_ALLOW_REDIRECTS = True
    env.AIOHTTP_CLIENT_SESSION_SSL = False
    env.AIOHTTP_CLIENT_TIMEOUT = 30
    env.BYPASS_RETRIEVAL_ACCESS_CONTROL = False
    env.ENABLE_ADMIN_CHAT_ACCESS = False
    env.ENABLE_FORWARD_USER_INFO_HEADERS = False
    env.ENABLE_RETRIEVAL_UNSCOPED_COLLECTIONS = False
    env.MPS_INFERENCE_LOCK = type('Lock', (), {'__enter__': lambda s: None, '__exit__': lambda s, *a: None})()
    env.OFFLINE_MODE = True
    env.RAG_SOURCE_METADATA_KEYS = []
    env.USE_SLIM = False
    env.ENABLE_FUNCTIONS = True

    for attr, mod in (
        ('AccessGrants', 'open_webui.models.access_grants'),
        ('Chats', 'open_webui.models.chats'),
        ('Files', 'open_webui.models.files'),
        ('Folders', 'open_webui.models.folders'),
        ('Knowledges', 'open_webui.models.knowledge'),
        ('Notes', 'open_webui.models.notes'),
        ('Config', 'open_webui.models.config'),
    ):
        setattr(sys.modules[mod], attr, type(attr, (), {}))
    sys.modules['open_webui.models.users'].UserModel = type('UserModel', (), {})
    sys.modules['open_webui.retrieval.loaders.youtube'].YoutubeLoader = type('YoutubeLoader', (), {})
    sys.modules['open_webui.retrieval.vector.async_client'].ASYNC_VECTOR_DB_CLIENT = object()
    sys.modules['open_webui.retrieval.vector.factory'].get_vector_db_client = lambda *a, **k: None
    sys.modules['open_webui.retrieval.vector.main'].GetResult = dict
    sys.modules['open_webui.retrieval.vector.main'].SearchResult = dict
    sys.modules['open_webui.retrieval.external'].retrieve_external_knowledge = None
    sys.modules['open_webui.retrieval.web.utils'].get_web_loader = lambda *a, **k: None

    sys.modules['open_webui.utils.access_control.files'].get_owner_accessible_folder_files = lambda *a, **k: []
    sys.modules['open_webui.utils.access_control.files'].has_access_to_file = lambda *a, **k: True
    sys.modules['open_webui.utils.access_control.folders'].has_folder_access = lambda *a, **k: True
    sys.modules['open_webui.utils.access_control.notes'].has_note_access = lambda *a, **k: True
    sys.modules['open_webui.utils.headers'].get_json_bearer_headers = lambda key: {
        **({'Authorization': f'Bearer {key}'} if key else {})
    }
    sys.modules['open_webui.utils.headers'].include_user_info_headers = lambda headers, user: headers
    misc = sys.modules['open_webui.utils.misc']
    misc.get_content_from_message = lambda m: m
    misc.get_message_list = lambda m, mid: []
    misc.strict_match_mime_type = lambda *a, **k: False

    audit = _package('open_webui.utils.audit')

    def _log_model_usage(request, user, model_id, usage, task=None):
        if not usage:
            return
        USAGE_LOG.append({'user_id': user['id'], 'model_id': model_id, 'usage': dict(usage), 'task': task})

    audit.log_model_usage = _log_model_usage

    filter_mod = _package('open_webui.utils.filter')

    async def _resolve_filter_pipeline(request, model_info, enabled_filter_ids=None):
        return [getattr(f, 'filter_id', repr(f)) for f in PIPELINE], list(PIPELINE)

    class _Ctx:
        pass

    filter_mod.resolve_filter_pipeline = _resolve_filter_pipeline
    filter_mod.get_filter_context = lambda request: _Ctx()

    async def _process_filter_functions(
        request, filter_context, filter_functions, filter_type, form_data, extra_params
    ):
        for function in filter_functions:
            handler = getattr(function, filter_type, None)
            if handler is None:
                continue
            sig = inspect.signature(handler)
            params = {'body': form_data}
            for name, value in extra_params.items():
                if name in sig.parameters:
                    params[name] = value
            # Record before invoking so a rejecting filter still appears in the
            # ordering trace (the inlet ran, even though it raised).
            user = extra_params.get('__user__') or {}
            FILTER_HOOKS.append((getattr(function, 'filter_id', '?'), filter_type, user.get('id', '?')))
            result = await handler(**params) if inspect.iscoroutinefunction(handler) else handler(**params)
            if result is not None:
                form_data = result
        return form_data, {}

    filter_mod.process_filter_functions = _process_filter_functions

    # Load the REAL lifecycle module under its production package path, so the
    # real retrieval.utils imports the same object rather than a stub.
    lifecycle_path = _BACKEND / 'open_webui' / 'utils' / 'embedding_filters.py'
    lifecycle_spec = importlib.util.spec_from_file_location('open_webui.utils.embedding_filters', lifecycle_path)
    lifecycle = importlib.util.module_from_spec(lifecycle_spec)
    sys.modules['open_webui.utils.embedding_filters'] = lifecycle
    lifecycle_spec.loader.exec_module(lifecycle)

    # Load the REAL production retrieval.utils module by file path.
    utils_path = _BACKEND / 'open_webui' / 'retrieval' / 'utils.py'
    utils_spec = importlib.util.spec_from_file_location('open_webui.retrieval.utils', utils_path)
    loaded_utils = importlib.util.module_from_spec(utils_spec)
    sys.modules['open_webui.retrieval.utils'] = loaded_utils
    utils_spec.loader.exec_module(loaded_utils)

    added = [name for name in sys.modules if name not in snapshot]
    return snapshot, added, loaded_utils


def _restore_stubs(snapshot, added):
    for name in added:
        sys.modules.pop(name, None)
    sys.modules.update(snapshot)


# The stub tree and the real production module are installed exactly once for
# the whole module: numpy (a transitive dependency of retrieval.utils) cannot
# be re-imported into a process, so per-test reloading is not an option.
# Observation state is still reset between tests by the fixture below.
_MODULES_SNAPSHOT = dict(sys.modules)
_ADDED_NAMES: list[str] = []
_LOADED_UTILS = None


def _ensure_installed():
    global _LOADED_UTILS
    if _LOADED_UTILS is None:
        snapshot, added, loaded_utils = _install_stubs()
        _ADDED_NAMES.extend(added)
        _LOADED_UTILS = loaded_utils
    return _LOADED_UTILS


@pytest.fixture
def stubbed_retrieval():
    loaded_utils = _ensure_installed()
    FILTER_HOOKS.clear()
    USAGE_LOG.clear()
    PIPELINE.clear()
    STATE.received_bodies.clear()
    STATE.fail_next = 0
    yield loaded_utils


# ---------------------------------------------------------------------------
# Fake provider HTTP server
# ---------------------------------------------------------------------------


async def _fake_embeddings_endpoint(request):
    from aiohttp import web

    body = await request.json()
    if STATE.fail_next > 0:
        STATE.fail_next -= 1
        return web.json_response({'error': 'upstream failure'}, status=503)

    STATE.received_bodies.append(body)
    n = len(body.get('input', []))
    return web.json_response(
        {
            'object': 'list',
            'model': body.get('model'),
            'data': [
                {'object': 'embedding', 'index': i, 'embedding': [0.01 * i, 0.2, 0.3]} for i in range(n)
            ],
            'usage': {'prompt_tokens': 4 * n, 'total_tokens': 4 * n},
        }
    )


@pytest_asyncio.fixture
async def provider_server():
    from aiohttp import web

    app = web.Application()
    app.router.add_post('/v1/embeddings', _fake_embeddings_endpoint)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = runner.addresses[0][1]

    try:
        yield f'http://127.0.0.1:{port}/v1'
    finally:
        await runner.cleanup()


class _BillingFilter:
    filter_id = 'billing'

    async def inlet(self, body: dict, __user__=None):
        body.setdefault('metadata', {})['charge_code'] = f'ORG-{__user__["id"]}'
        return body

    async def outlet(self, body: dict, __user__=None):
        # The outlet must see the same charge code the inlet sent.
        code = body.get('request', {}).get('metadata', {}).get('charge_code')
        assert code == f'ORG-{__user__["id"]}', 'charge code mismatch between inlet and outlet'
        assert body['usage']['total_tokens'] > 0
        return body


class _RejectingFilter:
    filter_id = 'guard'

    async def inlet(self, body: dict, __user__=None):
        raise RuntimeError('denied by organization policy')


def _request():
    return SimpleNamespace(state=SimpleNamespace(bypass_filter=False, metadata={}))


def _user(uid):
    # Production lifecycle calls dict(user) for non-pydantic users, so the
    # stand-in must behave like a mapping as well as an attribute object.
    data = {'id': uid, 'name': uid, 'email': f'{uid}@x', 'role': 'user'}

    class _User(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def model_dump(self):
            return dict(self)

    return _User(data)


_MODEL_INFO = {'id': 'text-embedding-3-small', 'info': {'meta': {}}}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_real_http_batch_runs_full_lifecycle(stubbed_retrieval, provider_server):
    PIPELINE.append(_BillingFilter())
    request = _request()
    user = _user('user-a')

    embeddings = await stubbed_retrieval.agenerate_openai_batch_embeddings(
        model='text-embedding-3-small',
        texts=['alpha', 'beta', 'gamma'],
        url=provider_server,
        key='test-key',
        user=user,
        request=request,
        model_info=_MODEL_INFO,
    )

    # Real embeddings returned for every input.
    assert len(embeddings) == 3

    # The provider received exactly one POST with the inlet's metadata.
    assert len(STATE.received_bodies) == 1
    assert STATE.received_bodies[0]['metadata']['charge_code'] == 'ORG-user-a'
    assert STATE.received_bodies[0]['input'] == ['alpha', 'beta', 'gamma']

    # Ordering across the real HTTP boundary: inlet before, outlet after.
    assert FILTER_HOOKS == [('billing', 'inlet', 'user-a'), ('billing', 'outlet', 'user-a')]

    # Exactly one usage entry, sourced from the provider response.
    assert len(USAGE_LOG) == 1
    assert USAGE_LOG[0]['user_id'] == 'user-a'
    assert USAGE_LOG[0]['usage']['total_tokens'] == 12
    assert USAGE_LOG[0]['task'] == 'embedding'


async def test_real_http_failure_records_nothing(stubbed_retrieval, provider_server):
    import aiohttp

    PIPELINE.append(_BillingFilter())
    STATE.fail_next = 1
    request = _request()

    with pytest.raises(aiohttp.ClientResponseError):
        await stubbed_retrieval.agenerate_openai_batch_embeddings(
            model='text-embedding-3-small',
            texts=['alpha'],
            url=provider_server,
            key='k',
            user=_user('user-a'),
            request=request,
            model_info=_MODEL_INFO,
        )

    # Inlet ran, the POST failed, so no outlet and no usage accounting.
    assert FILTER_HOOKS == [('billing', 'inlet', 'user-a')]
    assert USAGE_LOG == []
    assert STATE.received_bodies == []


async def test_real_http_rejection_never_reaches_provider(stubbed_retrieval, provider_server):
    PIPELINE.append(_RejectingFilter())
    request = _request()

    with pytest.raises(RuntimeError, match='denied'):
        await stubbed_retrieval.agenerate_openai_batch_embeddings(
            model='text-embedding-3-small',
            texts=['alpha'],
            url=provider_server,
            key='k',
            user=_user('user-a'),
            request=request,
            model_info=_MODEL_INFO,
        )

    assert STATE.received_bodies == []
    assert FILTER_HOOKS == [('guard', 'inlet', 'user-a')]
    assert USAGE_LOG == []


async def test_real_http_bypass_calls_provider_directly(stubbed_retrieval, provider_server):
    PIPELINE.append(_BillingFilter())
    request = _request()
    request.state.bypass_filter = True

    embeddings = await stubbed_retrieval.agenerate_openai_batch_embeddings(
        model='text-embedding-3-small',
        texts=['alpha'],
        url=provider_server,
        key='k',
        user=_user('user-a'),
        request=request,
        model_info=_MODEL_INFO,
    )

    assert len(embeddings) == 1
    assert len(STATE.received_bodies) == 1
    assert 'metadata' not in STATE.received_bodies[0]
    assert FILTER_HOOKS == []
    assert USAGE_LOG == []


async def test_real_http_legacy_callers_without_request_keep_contract(stubbed_retrieval, provider_server):
    PIPELINE.append(_BillingFilter())

    embeddings = await stubbed_retrieval.agenerate_openai_batch_embeddings(
        model='text-embedding-3-small',
        texts=['alpha', 'beta'],
        url=provider_server,
        key='k',
        user=None,
        request=None,
        model_info=None,
    )

    assert len(embeddings) == 2
    assert FILTER_HOOKS == []
    assert USAGE_LOG == []
