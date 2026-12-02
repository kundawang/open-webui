"""Wiring tests: engine selection and the full rerank -> sort -> fallback path.

Model weights are never downloaded — every ML dependency is stubbed in
sys.modules before the Open WebUI modules are imported. These tests verify:

  * ``get_rf`` selects the in-process JinaReranker for engine ``jina`` and
    surfaces load failures deterministically,
  * ``get_reranking_function`` maps (query, LangChain Documents) onto the
    reranker with the configured batch size,
  * the ``RerankCompressor`` contract: documents are sorted by reranker
    scores, original metadata/citations travel with each document, and a
    ``None`` score result falls back to the original ordering.

The async checks use ``asyncio.run`` directly so the suite needs only pytest.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Minimal fakes
# --------------------------------------------------------------------------- #


class FakeDocument:
    """LangChain Document stand-in carrying page_content + metadata."""

    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = dict(metadata or {})


class ScriptedJinaReranker:
    """Reranker whose scores are fixed per call; records its inputs."""

    def __init__(self, scores=None, fail: bool = False):
        self._scores = scores
        self.fail = fail
        self.calls: list[tuple[list, int]] = []

    def predict(self, sentences, batch_size=32):
        if self.fail:
            raise RuntimeError('simulated jina failure')
        self.calls.append((sentences, batch_size))
        if self._scores is None:
            return [0.1] * len(sentences)
        assert len(self._scores) == len(sentences)
        return list(self._scores)


class FailingJinaConstructor:
    def __init__(self, *args, **kwargs):
        raise RuntimeError('model weights unavailable offline')


class _AutoModule(types.ModuleType):
    """Module that fabricates any missing attribute as a generic stub."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        stub = type(name, (), {'__init__': lambda self, *a, **k: None})
        setattr(self, name, stub)
        return stub


def _module(name, auto: bool = True):
    mod = _AutoModule(name) if auto else types.ModuleType(name)
    sys.modules[name] = mod
    return mod


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub_open_webui_packages():
    """Auto-stubbed open_webui package tree plus concrete leaf symbols."""
    for name in [
        'open_webui',
        'open_webui.retrieval',
        'open_webui.retrieval.models',
        'open_webui.models',
        'open_webui.models.access_grants',
        'open_webui.models.chats',
        'open_webui.models.files',
        'open_webui.models.folders',
        'open_webui.models.knowledge',
        'open_webui.models.notes',
        'open_webui.models.config',
        'open_webui.models.users',
        'open_webui.retrieval.loaders',
        'open_webui.retrieval.loaders.youtube',
        'open_webui.retrieval.vector',
        'open_webui.retrieval.web',
        'open_webui.utils',
        'open_webui.utils.access_control',
    ]:
        _module(name)

    base_mod = _module('open_webui.retrieval.models.base_reranker', auto=False)

    class BaseReranker:
        pass

    base_mod.BaseReranker = BaseReranker

    sys.modules['open_webui.retrieval.loaders.youtube'].YoutubeLoader = type('YoutubeLoader', (), {})
    external_knowledge = _module('open_webui.retrieval.external', auto=False)
    external_knowledge.retrieve_external_knowledge = lambda *a, **k: None

    async_client = _module('open_webui.retrieval.vector.async_client', auto=False)
    async_client.ASYNC_VECTOR_DB_CLIENT = types.SimpleNamespace()
    factory = _module('open_webui.retrieval.vector.factory', auto=False)
    factory.get_vector_db_client = lambda: None
    vector_main = _module('open_webui.retrieval.vector.main', auto=False)
    vector_main.GetResult = object
    vector_main.SearchResult = object
    web_utils = _module('open_webui.retrieval.web.utils', auto=False)
    web_utils.get_web_loader = lambda *a, **k: None

    ac_files = _module('open_webui.utils.access_control.files', auto=False)
    ac_files.get_owner_accessible_folder_files = lambda *a, **k: []
    ac_files.has_access_to_file = lambda *a, **k: False
    ac_folders = _module('open_webui.utils.access_control.folders', auto=False)
    ac_folders.has_folder_access = lambda *a, **k: False
    notes_ac = _module('open_webui.utils.access_control.notes', auto=False)
    notes_ac.has_note_access = lambda *a, **k: False
    headers = _module('open_webui.utils.headers', auto=False)
    headers.get_json_bearer_headers = lambda *a, **k: {}
    headers.include_user_info_headers = lambda h, *a, **k: h
    misc = _module('open_webui.utils.misc', auto=False)
    misc.get_content_from_message = lambda *a, **k: ''
    misc.get_message_list = lambda *a, **k: []
    misc.strict_match_mime_type = lambda *a, **k: False
    misc.calculate_sha256_string = lambda *a, **k: ''
    misc.sanitize_text_for_db = lambda *a, **k: ''


def _stub_env_config_constants():
    env = _module('open_webui.env', auto=False)
    for name, value in {
        'DEVICE_TYPE': 'cpu',
        'DOCKER': False,
        'USE_SLIM': False,
        'OFFLINE_MODE': False,
        'SENTENCE_TRANSFORMERS_BACKEND': 'torch',
        'SENTENCE_TRANSFORMERS_MODEL_KWARGS': None,
        'SENTENCE_TRANSFORMERS_CROSS_ENCODER_BACKEND': 'torch',
        'SENTENCE_TRANSFORMERS_CROSS_ENCODER_MODEL_KWARGS': None,
        'SENTENCE_TRANSFORMERS_CROSS_ENCODER_SIGMOID_ACTIVATION_FUNCTION': True,
        'RAG_JINA_RERANKER_MAX_DOC_TOKENS': 8000,
        'AIOHTTP_CLIENT_ALLOW_REDIRECTS': False,
        'AIOHTTP_CLIENT_SESSION_SSL': False,
        'AIOHTTP_CLIENT_TIMEOUT': 300,
        'BYPASS_RETRIEVAL_ACCESS_CONTROL': False,
        'ENABLE_ADMIN_CHAT_ACCESS': False,
        'ENABLE_FORWARD_USER_INFO_HEADERS': False,
        'ENABLE_RETRIEVAL_UNSCOPED_COLLECTIONS': False,
        'RAG_SOURCE_METADATA_KEYS': [],
        'REQUESTS_VERIFY': True,
    }.items():
        setattr(env, name, value)
    env.MPS_INFERENCE_LOCK = _NullLock()

    constants = _module('open_webui.constants', auto=False)

    class ERROR_MESSAGES:
        @staticmethod
        def DEFAULT(e, msg=''):
            return f'{msg}: {e}'

    constants.ERROR_MESSAGES = ERROR_MESSAGES

    config = _module('open_webui.config', auto=False)
    config.RAG_EMBEDDING_PREFIX_FIELD_NAME = None
    config.VECTOR_DB = ''
    config.RAG_RERANKING_MODEL_AUTO_UPDATE = False
    config.RAG_RERANKING_MODEL_TRUST_REMOTE_CODE = True

    class _Config:
        @classmethod
        async def get(cls, *a, **k):
            return None

        @classmethod
        async def get_many(cls, *keys):
            return {key: None for key in keys}

    config.Config = _Config
    # utils.py imports Config from open_webui.models.config as well.
    sys.modules['open_webui.models.config'].Config = _Config


def _stub_third_party():
    """Stub numpy/web/ML/langchain/pydantic/fastapi with the symbols used."""
    np_mod = _module('numpy', auto=False)

    class _NDArray:
        pass

    def _asarray(value, dtype=None):
        # Tiny shim covering the call shapes in cosine_similarity().
        arr = types.SimpleNamespace()
        if isinstance(value, list) and value and isinstance(value[0], list):
            arr.shape = (len(value), len(value[0]))
        else:
            arr.shape = (len(value) if hasattr(value, '__len__') else 1,)

        def reshape(*shape):
            return arr

        arr.reshape = reshape
        return arr

    np_mod.asarray = _asarray
    np_mod.ndarray = _NDArray
    np_mod.array = lambda *a, **k: []
    np_mod.linalg = types.SimpleNamespace(norm=lambda *a, **k: 1.0)

    aiohttp = _module('aiohttp', auto=False)
    aiohttp.ClientSession = type('ClientSession', (), {})
    aiohttp.ClientTimeout = lambda *a, **k: None
    requests_mod = _module('requests', auto=False)
    requests_mod.post = lambda *a, **k: None
    tiktoken = _module('tiktoken', auto=False)
    tiktoken.get_encoding = lambda *a, **k: None

    _module('langchain_classic')
    lc_retrievers = _module('langchain_classic.retrievers', auto=False)
    lc_retrievers.ContextualCompressionRetriever = type('ContextualCompressionRetriever', (), {})
    lc_retrievers.EnsembleRetriever = type('EnsembleRetriever', (), {})

    _module('langchain_core')
    lc_documents = _module('langchain_core.documents', auto=False)

    # Minimal pydantic shim: BaseDocumentCompressor is a pydantic model whose
    # real metaclass rejects plain construction without the full dependency.
    pydantic = _module('pydantic', auto=False)

    class _BaseModel:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def model_dump(self, **kwargs):
            return self.__dict__.copy()

    class _PydanticConfig:
        extra = 'ignore'
        arbitrary_types_allowed = False

    _BaseModel.Config = _PydanticConfig
    pydantic.BaseModel = _BaseModel

    class Document:
        def __init__(self, page_content='', metadata=None, **kwargs):
            self.page_content = page_content
            self.metadata = dict(metadata or {})

    class BaseDocumentCompressor(_BaseModel):
        pass

    lc_documents.Document = Document
    lc_documents.BaseDocumentCompressor = BaseDocumentCompressor
    lc_callbacks = _module('langchain_core.callbacks', auto=False)
    lc_callbacks.CallbackManagerForRetrieverRun = object
    lc_callbacks.Callbacks = object
    lc_retrievers_core = _module('langchain_core.retrievers', auto=False)

    class BaseRetriever:
        pass

    lc_retrievers_core.BaseRetriever = BaseRetriever

    fastapi = _module('fastapi', auto=False)

    class HTTPException(Exception):
        def __init__(self, status_code=500, detail=''):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    fastapi.HTTPException = HTTPException

    return {'Document': Document, 'HTTPException': HTTPException}


def _install_common_stubs(monkeypatch):
    _stub_open_webui_packages()
    _stub_env_config_constants()
    return _stub_third_party()


def _load_module(full_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def wiring(monkeypatch):
    stubs = _install_common_stubs(monkeypatch)
    retrieval_utils = _load_module(
        'open_webui.retrieval.utils',
        BACKEND_DIR / 'open_webui' / 'retrieval' / 'utils.py',
    )
    jina = _load_module(
        'open_webui.retrieval.models.jina',
        BACKEND_DIR / 'open_webui' / 'retrieval' / 'models' / 'jina.py',
    )
    return {**stubs, 'utils': retrieval_utils, 'jina': jina}


# --------------------------------------------------------------------------- #
# get_rf: exercise the real function body extracted from routers/retrieval.py
# --------------------------------------------------------------------------- #


def _load_router_get_rf(jina_class):
    """Exec the real get_rf source with its imports redirected to fakes."""
    router_path = BACKEND_DIR / 'open_webui' / 'routers' / 'retrieval.py'
    source = router_path.read_text()

    fake_logger = types.SimpleNamespace(
        info=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )

    class FakeExternal:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    namespace = {
        'log': fake_logger,
        'USE_SLIM': False,
        'DEVICE_TYPE': 'cpu',
        'DOCKER': False,
        'RAG_JINA_RERANKER_MAX_DOC_TOKENS': 8000,
        'RAG_RERANKING_MODEL_AUTO_UPDATE': False,
        'RAG_RERANKING_MODEL_TRUST_REMOTE_CODE': True,
        'ERROR_MESSAGES': types.SimpleNamespace(DEFAULT=lambda e, msg='': f'{msg}: {e}'),
        'get_model_path': lambda model, auto_update=False: f'/cache/{model}',
        '_JINA_CLASS': jina_class,
        'ExternalReranker': FakeExternal,
    }

    start = source.index('def get_rf(')
    rest = source[start:]
    end_markers = ['\n\n# API routes', '\n\n@router', '\n\ndef ']
    ends = [rest.find(m) for m in end_markers if rest.find(m) != -1]
    func_source = rest[: min(ends)] if ends else rest
    func_source = func_source.replace(
        'from open_webui.retrieval.models.jina import JinaReranker',
        'JinaReranker = _JINA_CLASS',
    )
    func_source = func_source.replace(
        'from open_webui.retrieval.models.external import ExternalReranker\n\n',
        '',
    )
    exec(func_source, namespace)
    return namespace['get_rf']


def test_get_rf_selects_jina_reranker_for_jina_engine(wiring):
    constructed = {}

    class RecordingJina(wiring['jina'].JinaReranker):
        def __init__(self, model_name_or_path, **kwargs):
            constructed['path'] = model_name_or_path
            constructed['kwargs'] = kwargs

    get_rf = _load_router_get_rf(RecordingJina)
    rf = get_rf(engine='jina', reranking_model='jinaai/jina-reranker-v3')

    assert isinstance(rf, RecordingJina)
    assert constructed['path'] == '/cache/jinaai/jina-reranker-v3'
    assert constructed['kwargs']['device'] == 'cpu'
    assert constructed['kwargs']['max_doc_tokens'] == 8000
    assert constructed['kwargs']['trust_remote_code'] is True


def test_get_rf_jina_load_failure_raises_deterministic_error(wiring):
    get_rf = _load_router_get_rf(FailingJinaConstructor)
    with pytest.raises(Exception, match='Error loading Jina reranking model'):
        get_rf(engine='jina', reranking_model='jinaai/jina-reranker-v3.5')


def test_get_rf_external_engine_unaffected_by_jina_path(wiring):
    get_rf = _load_router_get_rf(FailingJinaConstructor)
    rf = get_rf(
        engine='external',
        reranking_model='reranker',
        external_reranker_url='http://svc/v1/rerank',
        external_reranker_api_key='key',
    )
    assert rf.kwargs['url'] == 'http://svc/v1/rerank'
    assert rf.kwargs['api_key'] == 'key'


# --------------------------------------------------------------------------- #
# get_reranking_function: query + Documents -> reranker mapping
# --------------------------------------------------------------------------- #


def test_reranking_function_maps_documents_and_batch_size(wiring):
    reranker = ScriptedJinaReranker(scores=[0.9, 0.1, 0.5])
    fn = wiring['utils'].get_reranking_function(
        reranking_engine='jina',
        reranking_model='jinaai/jina-reranker-v3',
        reranking_function=reranker,
        reranking_batch_size=7,
    )
    docs = [FakeDocument(f'content {i}', metadata={'source': f'src-{i}'}) for i in range(3)]

    scores = fn('my query', docs)

    assert scores == [0.9, 0.1, 0.5]
    sentences, batch_size = reranker.calls[0]
    assert batch_size == 7
    assert [pair[0] for pair in sentences] == ['my query'] * 3
    assert [pair[1] for pair in sentences] == ['content 0', 'content 1', 'content 2']


def test_reranking_function_none_when_no_reranker(wiring):
    assert wiring['utils'].get_reranking_function('jina', 'model', None) is None


# --------------------------------------------------------------------------- #
# RerankCompressor contract: sorting, citations, fallback on None
# --------------------------------------------------------------------------- #


def _compressor(wiring, reranker, top_n=10, r_score=0.0):
    fn = wiring['utils'].get_reranking_function('jina', 'model', reranker)
    return wiring['utils'].RerankCompressor(
        embedding_function=None,
        top_n=top_n,
        reranking_function=fn,
        r_score=r_score,
    )


def test_compressor_sorts_by_jina_scores_and_keeps_citations(wiring):
    reranker = ScriptedJinaReranker(scores=[0.2, 0.95, 0.6])

    docs = [
        FakeDocument('first doc', {'source': 'cite-a', 'file_id': 'a'}),
        FakeDocument('second doc', {'source': 'cite-b', 'file_id': 'b'}),
        FakeDocument('third doc', {'source': 'cite-c', 'file_id': 'c'}),
    ]
    result = asyncio.run(_compressor(wiring, reranker, top_n=3).acompress_documents(docs, 'query'))

    assert [doc.metadata['source'] for doc in result] == ['cite-b', 'cite-c', 'cite-a']
    assert [doc.metadata['file_id'] for doc in result] == ['b', 'c', 'a']
    # Score is written onto each document's own metadata, never cross-paired.
    assert abs(result[0].metadata['score'] - 0.95) < 1e-9
    assert result[0].page_content == 'second doc'


def test_compressor_respects_top_n(wiring):
    reranker = ScriptedJinaReranker(scores=[0.2, 0.95, 0.6, 0.4])
    docs = [FakeDocument(f'doc {i}', {'source': f'src-{i}'}) for i in range(4)]

    result = asyncio.run(_compressor(wiring, reranker, top_n=2).acompress_documents(docs, 'query'))
    assert len(result) == 2
    assert [doc.metadata['source'] for doc in result] == ['src-1', 'src-2']


def test_compressor_falls_back_to_original_order_on_none(wiring):
    # Mirror JinaReranker.predict: any inference exception becomes None, which
    # is the signal RerankCompressor uses to retain the original ordering.
    class NoneOnFailure:
        def predict(self, sentences, batch_size=32):
            return None

    docs = [FakeDocument(f'doc {i}', {'source': f'src-{i}'}) for i in range(3)]
    result = asyncio.run(_compressor(wiring, NoneOnFailure()).acompress_documents(docs, 'query'))

    assert [doc.metadata['source'] for doc in result] == ['src-0', 'src-1', 'src-2']


def test_compressor_empty_documents_returns_empty(wiring):
    reranker = ScriptedJinaReranker()
    result = asyncio.run(_compressor(wiring, reranker, top_n=5).acompress_documents([], 'query'))
    assert result == []
    assert reranker.calls == []


def test_compressor_relevance_threshold_filters_scores(wiring):
    reranker = ScriptedJinaReranker(scores=[0.05, 0.8, 0.4])
    docs = [FakeDocument(f'doc {i}', {'source': f'src-{i}'}) for i in range(3)]

    result = asyncio.run(_compressor(wiring, reranker, r_score=0.3).acompress_documents(docs, 'query'))
    assert [doc.metadata['source'] for doc in result] == ['src-1', 'src-2']
