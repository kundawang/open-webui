"""Tests for source-aware dedup in retrieval merge.

Verifies that merge_and_sort_query_results dedups by stable source
identity + segment identity instead of content hash alone:

- identical text in two files with the same name but different IDs stays
  citable for both sources;
- the same chunk recalled by multiple queries keeps only its best score;
- legacy metadata without file_id/hash falls back deterministically and
  never mixes different user-visible sources;
- sorting and the k cap stay predictable.

The backend dependency stack is not required: third-party and open_webui
imports are stubbed so the real open_webui/retrieval/utils.py can be
loaded directly by path.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
UTILS_PATH = BACKEND_DIR / 'open_webui' / 'retrieval' / 'utils.py'


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _StubDocument:
    def __init__(self, page_content='', metadata=None, **kwargs):
        self.page_content = page_content
        self.metadata = metadata or {}


def _stub_class(name):
    return type(name, (), {})


def _load_utils():
    if 'open_webui.retrieval.utils' in sys.modules:
        return sys.modules['open_webui.retrieval.utils']

    _stub_module('aiohttp')
    _stub_module('numpy')
    _stub_module('requests')
    _stub_module('tiktoken')
    _stub_module('fastapi', HTTPException=_stub_class('HTTPException'))
    _stub_module('langchain_classic')
    _stub_module(
        'langchain_classic.retrievers',
        ContextualCompressionRetriever=_stub_class('ContextualCompressionRetriever'),
        EnsembleRetriever=_stub_class('EnsembleRetriever'),
    )
    _stub_module('langchain_core')
    _stub_module(
        'langchain_core.documents',
        Document=_StubDocument,
        BaseDocumentCompressor=_stub_class('BaseDocumentCompressor'),
    )
    _stub_module(
        'langchain_core.callbacks',
        CallbackManagerForRetrieverRun=_stub_class('CallbackManagerForRetrieverRun'),
        Callbacks=_stub_class('Callbacks'),
    )
    _stub_module('langchain_core.retrievers', BaseRetriever=_stub_class('BaseRetriever'))

    _stub_module('open_webui')
    _stub_module('open_webui.retrieval')
    _stub_module('open_webui.config', RAG_EMBEDDING_PREFIX_FIELD_NAME='prefix', VECTOR_DB='chroma')
    _stub_module('open_webui.constants', ERROR_MESSAGES=types.SimpleNamespace())
    _stub_module(
        'open_webui.env',
        AIOHTTP_CLIENT_ALLOW_REDIRECTS=False,
        AIOHTTP_CLIENT_SESSION_SSL=True,
        AIOHTTP_CLIENT_TIMEOUT=10,
        BYPASS_RETRIEVAL_ACCESS_CONTROL=False,
        ENABLE_ADMIN_CHAT_ACCESS=False,
        ENABLE_FORWARD_USER_INFO_HEADERS=False,
        ENABLE_RETRIEVAL_UNSCOPED_COLLECTIONS=False,
        MPS_INFERENCE_LOCK=None,
        OFFLINE_MODE=False,
        RAG_SOURCE_METADATA_KEYS=[],
        USE_SLIM=False,
    )
    _stub_module('open_webui.models')
    _stub_module('open_webui.models.access_grants', AccessGrants=_stub_class('AccessGrants'))
    _stub_module('open_webui.models.chats', Chats=_stub_class('Chats'))
    _stub_module('open_webui.models.files', Files=_stub_class('Files'))
    _stub_module('open_webui.models.folders', Folders=_stub_class('Folders'))
    _stub_module('open_webui.models.knowledge', Knowledges=_stub_class('Knowledges'))
    _stub_module('open_webui.models.notes', Notes=_stub_class('Notes'))
    _stub_module('open_webui.models.config', Config=_stub_class('Config'))
    _stub_module('open_webui.models.users', UserModel=_stub_class('UserModel'))
    _stub_module('open_webui.retrieval.loaders')
    _stub_module('open_webui.retrieval.loaders.youtube', YoutubeLoader=_stub_class('YoutubeLoader'))
    _stub_module('open_webui.retrieval.vector')
    _stub_module('open_webui.retrieval.vector.async_client', ASYNC_VECTOR_DB_CLIENT=None)
    _stub_module('open_webui.retrieval.external', retrieve_external_knowledge=lambda *a, **k: None)
    _stub_module('open_webui.retrieval.vector.factory', get_vector_db_client=lambda: None)
    _stub_module(
        'open_webui.retrieval.vector.main',
        GetResult=_stub_class('GetResult'),
        SearchResult=_stub_class('SearchResult'),
    )
    _stub_module('open_webui.retrieval.web')
    _stub_module('open_webui.retrieval.web.utils', get_web_loader=lambda *a, **k: None)
    _stub_module('open_webui.utils')
    _stub_module('open_webui.utils.access_control')
    _stub_module(
        'open_webui.utils.access_control.files',
        get_owner_accessible_folder_files=lambda *a, **k: [],
        has_access_to_file=lambda *a, **k: False,
    )
    _stub_module('open_webui.utils.access_control.folders', has_folder_access=lambda *a, **k: False)
    _stub_module('open_webui.utils.access_control.notes', has_note_access=lambda *a, **k: False)
    _stub_module(
        'open_webui.utils.headers',
        get_json_bearer_headers=lambda token: {},
        include_user_info_headers=lambda headers, user: headers,
    )
    _stub_module(
        'open_webui.utils.misc',
        get_content_from_message=lambda *a: '',
        get_message_list=lambda *a: [],
        strict_match_mime_type=lambda *a: False,
    )

    spec = importlib.util.spec_from_file_location('open_webui.retrieval.utils', UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules['open_webui.retrieval.utils'] = module
    spec.loader.exec_module(module)
    return module


utils = _load_utils()
CHUNK_HASH_KEY = utils.CHUNK_HASH_KEY
merge_and_sort_query_results = utils.merge_and_sort_query_results


def _result(items):
    """Build a query result dict from (distance, document, metadata) triples."""
    distances, documents, metadatas = zip(*items)
    return {
        'distances': [list(distances)],
        'documents': [list(documents)],
        'metadatas': [list(metadatas)],
    }


def test_identical_text_same_name_different_file_ids_keeps_both_sources():
    """Two files with the same name but different IDs, same body text,
    recalled by duplicate queries: both sources stay citable, each with
    its best score."""
    text = '同一段正文，出现在两份同名文件中。'
    meta_a = {'file_id': 'file-A', 'source': 'report.md', 'name': 'report.md'}
    meta_b = {'file_id': 'file-B', 'source': 'report.md', 'name': 'report.md'}

    query_1 = _result([(0.90, text, dict(meta_a)), (0.80, text, dict(meta_b))])
    query_2 = _result([(0.95, text, dict(meta_a)), (0.70, text, dict(meta_b))])

    merged = merge_and_sort_query_results([query_1, query_2], k=10)

    documents = merged['documents'][0]
    metadatas = merged['metadatas'][0]
    distances = merged['distances'][0]

    # Both sources survive — text, score and source correspond one-to-one.
    assert documents == [text, text]
    score_by_file = {m['file_id']: d for m, d in zip(metadatas, distances)}
    assert score_by_file == {'file-A': 0.95, 'file-B': 0.80}
    # Each kept metadata still points at its own source.
    assert {m['source'] for m in metadatas} == {'report.md'}
    assert {m['file_id'] for m in metadatas} == {'file-A', 'file-B'}
    # Sorted by descending score.
    assert distances == sorted(distances, reverse=True)


def test_same_source_chunk_recalled_by_multiple_queries_keeps_best_score():
    text = '同一来源的同一片段被多个查询重复召回。'
    meta = {'file_id': 'file-A', 'source': 'a.md', 'name': 'a.md'}

    results = [
        _result([(0.50, text, dict(meta))]),
        _result([(0.90, text, dict(meta))]),
        _result([(0.70, text, dict(meta))]),
    ]
    merged = merge_and_sort_query_results(results, k=10)

    assert merged['documents'][0] == [text]
    assert merged['distances'][0] == [0.90]
    assert merged['metadatas'][0][0]['file_id'] == 'file-A'


def test_precomputed_chunk_hash_used_for_segment_identity():
    """Metadata carrying CHUNK_HASH_KEY (as produced by the search
    pipeline) dedups identically to raw content hashing."""
    text = '带预计算哈希的片段。'
    chunk_hash = utils._content_hash(text)
    meta_a = {'file_id': 'file-A', 'source': 'a.md', CHUNK_HASH_KEY: chunk_hash}
    meta_b = {'file_id': 'file-B', 'source': 'b.md', CHUNK_HASH_KEY: chunk_hash}

    merged = merge_and_sort_query_results(
        [_result([(0.9, text, meta_a), (0.8, text, meta_b)])], k=10
    )

    assert merged['documents'][0] == [text, text]
    assert {m['file_id'] for m in merged['metadatas'][0]} == {'file-A', 'file-B'}


def test_legacy_metadata_without_file_id_keeps_distinct_visible_sources():
    """Old metadata without file_id/hash: deterministic fallback on the
    user-visible source name — different visible sources never mix."""
    text = '旧元数据片段，没有 file_id 也没有 hash。'

    merged = merge_and_sort_query_results(
        [_result([(0.9, text, {'source': 'alpha.md'}), (0.8, text, {'source': 'beta.md'})])],
        k=10,
    )

    assert merged['documents'][0] == [text, text]
    assert {m['source'] for m in merged['metadatas'][0]} == {'alpha.md', 'beta.md'}


def test_legacy_metadata_same_visible_source_merges_with_best_score():
    text = '旧元数据片段。'

    merged = merge_and_sort_query_results(
        [
            _result([(0.5, text, {'source': 'alpha.md'})]),
            _result([(0.6, text, {'source': 'alpha.md'})]),
        ],
        k=10,
    )

    assert merged['documents'][0] == [text]
    assert merged['distances'][0] == [0.6]


def test_legacy_metadata_hash_fallback_distinguishes_sources():
    """With neither file_id nor source, the file-level hash is the
    deterministic fallback identity."""
    text = '只有文件级 hash 的旧片段。'

    merged = merge_and_sort_query_results(
        [_result([(0.9, text, {'hash': 'hash-1'}), (0.8, text, {'hash': 'hash-2'})])],
        k=10,
    )

    assert merged['documents'][0] == [text, text]
    assert {m['hash'] for m in merged['metadatas'][0]} == {'hash-1', 'hash-2'}


def test_k_cap_and_descending_sort_are_predictable():
    results = _result(
        [
            (0.30, 'doc-a', {'file_id': 'f-a'}),
            (0.90, 'doc-b', {'file_id': 'f-b'}),
            (0.50, 'doc-c', {'file_id': 'f-c'}),
            (0.10, 'doc-d', {'file_id': 'f-d'}),
        ]
    )

    merged = merge_and_sort_query_results([results], k=2)

    assert merged['documents'][0] == ['doc-b', 'doc-c']
    assert merged['distances'][0] == [0.90, 0.50]
    assert [m['file_id'] for m in merged['metadatas'][0]] == ['f-b', 'f-c']


def test_empty_and_malformed_results_are_skipped():
    merged = merge_and_sort_query_results(
        [{}, {'distances': [[]], 'documents': [[]], 'metadatas': [[]]}], k=5
    )
    assert merged == {'distances': [[]], 'documents': [[]], 'metadatas': [[]]}


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
