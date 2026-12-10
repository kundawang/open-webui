"""Tests for the configurable pgvector PostgreSQL text search configuration.

The pure helper tests run anywhere. The client/integration tests exercise a real
PostgreSQL + pgvector cluster and are skipped unless ``PG502_TEST_DSN`` points
at one (for example the disposable cluster provisioned under
``artifacts/pg-dist`` on port 55433).

The integration scenarios mirror the task requirements:

* unset configuration stays ``simple`` (historical behaviour);
* index creation and keyword queries use the same configured tsconfig;
* switching configuration rebuilds the GIN index safely (transactional
  DROP+CREATE in client initialisation) and the new stemming reaches the
  previously-missed inflected documents (Dutch ``factuur``/``facturen`` and
  English ``invoice``/``invoices``);
* illegal / uninstalled values are rejected and do not destroy an existing
  working index;
* collection (tenant) filtering and the vector branch keep working.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from open_webui.retrieval.vector.fts_config import (
    BUILTIN_TEXT_SEARCH_CONFIGS,
    InvalidTextSearchConfig,
    extract_ts_config_from_indexdef,
    normalize_text_search_config,
    quote_text_search_config,
)
from sqlalchemy import create_engine, text

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
TEST_DSN = os.environ.get('PG502_TEST_DSN')


# ---------------------------------------------------------------------------
# Pure helper tests (no database, no application config import side effects)
# ---------------------------------------------------------------------------


def test_default_and_normalization():
    assert normalize_text_search_config(None) == 'simple'
    assert normalize_text_search_config('') == 'simple'
    assert normalize_text_search_config('   ') == 'simple'
    assert normalize_text_search_config('dutch') == 'dutch'
    assert normalize_text_search_config('  DUTCH ') == 'dutch'
    assert normalize_text_search_config('English') == 'english'
    assert normalize_text_search_config('my_custom_cfg') == 'my_custom_cfg'
    assert 'dutch' in BUILTIN_TEXT_SEARCH_CONFIGS
    assert 'english' in BUILTIN_TEXT_SEARCH_CONFIGS
    assert 'simple' in BUILTIN_TEXT_SEARCH_CONFIGS


@pytest.mark.parametrize(
    'bad',
    [
        'dutch; DROP TABLE document_chunk;--',
        "dutch' OR '1'='1",
        'dutch config',
        '1dutch',
        'dutch.config',
        'dutch/dutch',
        '',  # empty is actually the default -> handled separately below
    ],
)
def test_invalid_config_names_rejected(bad: str):
    if bad == '':
        assert normalize_text_search_config(bad) == 'simple'
        return
    with pytest.raises(InvalidTextSearchConfig):
        normalize_text_search_config(bad)


def test_quote_literal_is_safe():
    assert quote_text_search_config('dutch') == "'dutch'"
    with pytest.raises(InvalidTextSearchConfig):
        quote_text_search_config("dutch'--")


def test_extract_config_from_indexdef_forms():
    assert (
        extract_ts_config_from_indexdef(
            'CREATE INDEX idx ON public.document_chunk USING gin '
            "(to_tsvector('dutch'::regconfig, COALESCE(text, ''::text)))"
        )
        == 'dutch'
    )
    assert (
        extract_ts_config_from_indexdef(
            "CREATE INDEX idx ON document_chunk USING GIN (to_tsvector('simple', coalesce(text, '')))"
        )
        == 'simple'
    )
    assert extract_ts_config_from_indexdef(None) is None
    assert extract_ts_config_from_indexdef('CREATE TABLE x (id text)') is None


def test_pgvector_source_has_no_hardcoded_simple_fts():
    """The client must derive both index DDL and query SQL from the config."""
    source = (BACKEND_DIR / 'open_webui' / 'retrieval' / 'vector' / 'dbs' / 'pgvector.py').read_text(encoding='utf-8')
    assert "to_tsvector('simple'" not in source
    assert "plainto_tsquery('simple'" not in source
    assert 'PGVECTOR_TEXT_SEARCH_CONFIG' in source
    assert 'quote_text_search_config' in source
    assert 'validate_text_search_config_available' in source
    assert 'extract_ts_config_from_indexdef' in source


def _config_subprocess_env() -> dict[str, str]:
    """Environment for a fresh interpreter importing open_webui.config.

    Forces the pgvector branch so config.py does not import the optional
    chromadb driver; PGVECTOR_DB_URL is only shape-validated at import time.
    """
    env = dict(os.environ)
    env['PYTHONPATH'] = str(BACKEND_DIR) + os.pathsep + env.get('PYTHONPATH', '')
    env['WEBUI_SECRET_KEY'] = 'pytest-verification-secret-key'
    env['VECTOR_DB'] = 'pgvector'
    env['PGVECTOR_DB_URL'] = TEST_DSN or ('postgresql+psycopg://verify:verify@127.0.0.1:5432/verify')
    return env


def test_config_module_rejects_malformed_env_at_import():
    """A malicious/illegal PGVECTOR_TEXT_SEARCH_CONFIG must abort config load."""
    env = _config_subprocess_env()
    env['PGVECTOR_TEXT_SEARCH_CONFIG'] = 'dutch; DROP TABLE document_chunk;--'
    proc = subprocess.run(
        [sys.executable, '-c', 'import open_webui.config'],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=120,
    )
    assert proc.returncode != 0
    assert 'Invalid PostgreSQL text search configuration' in (proc.stderr + proc.stdout)


def test_config_module_defaults_to_simple_when_unset():
    env = _config_subprocess_env()
    env.pop('PGVECTOR_TEXT_SEARCH_CONFIG', None)
    proc = subprocess.run(
        [
            sys.executable,
            '-c',
            'import open_webui.config as c; print("CONFIG=" + c.PGVECTOR_TEXT_SEARCH_CONFIG)',
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'CONFIG=simple' in proc.stdout


# ---------------------------------------------------------------------------
# Real PostgreSQL + pgvector integration tests
# ---------------------------------------------------------------------------

pytest_integration = pytest.mark.skipif(
    not TEST_DSN,
    reason='Set PG502_TEST_DSN to a PostgreSQL+pgvector DSN to run client integration tests',
)


def _vector_for(index: int, dim: int = 1536) -> list[float]:
    """Deterministic, non-zero vector so the vector branch has real norms."""
    return [0.01 * (((index * 3 + j) % 13) - 6) for j in range(dim)]


@pytest_integration
def test_pgvector_client_fts_config_switch_rebuild_and_corpus(monkeypatch):
    import fts_corpus as corpus
    from open_webui.retrieval.vector.dbs import pgvector as pgv

    # Point the module-level client configuration at the verification cluster.
    monkeypatch.setattr(pgv, 'PGVECTOR_DB_URL', TEST_DSN)

    engine = create_engine(TEST_DSN)
    try:
        # Deterministic slate: drop the runtime-managed table so the first
        # client in this test creates the 'simple' index from scratch.
        with engine.begin() as conn:
            conn.execute(text('DROP TABLE IF EXISTS document_chunk CASCADE'))

        def indexdef() -> str | None:
            with engine.connect() as conn:
                return conn.execute(
                    text("SELECT indexdef FROM pg_indexes WHERE tablename='document_chunk' AND indexname=:name"),
                    {'name': pgv.TEXT_SEARCH_INDEX_NAME},
                ).scalar()

        def index_valid() -> bool:
            with engine.connect() as conn:
                return bool(
                    conn.execute(
                        text(
                            'SELECT indisvalid FROM pg_index i '
                            'JOIN pg_class c ON c.oid=i.indexrelid '
                            'WHERE c.relname=:name'
                        ),
                        {'name': pgv.TEXT_SEARCH_INDEX_NAME},
                    ).scalar()
                )

        collection = corpus.COLLECTION_NAME

        def make_items() -> list[dict[str, Any]]:
            items = []
            for idx, row in enumerate(corpus.FIXED_CORPUS):
                items.append(
                    {
                        'id': row['id'],
                        'vector': _vector_for(idx),
                        'text': row['text'],
                        'metadata': {'lang': row['lang'], 'topic': row['topic']},
                    }
                )
            # Tenant-isolation sentinel in a different collection.
            items.append(
                {
                    'id': 'other-col-factuur-sentinel',
                    'vector': _vector_for(99),
                    'text': 'factuur factuur factuur (other collection sentinel)',
                    'metadata': {'lang': 'nl'},
                }
            )
            return items

        # ---- Phase 1: historical default 'simple' ---------------------------
        monkeypatch.setattr(pgv, 'PGVECTOR_TEXT_SEARCH_CONFIG', 'simple')
        client_simple = pgv.PgvectorClient()
        try:
            assert extract_ts_config_from_indexdef(indexdef()) == 'simple'
            client_simple.upsert(
                collection, [item for item in make_items() if item['id'] != 'other-col-factuur-sentinel']
            )
            client_simple.upsert(
                'other-col', [next(item for item in make_items() if item['id'] == 'other-col-factuur-sentinel')]
            )

            result_nl = client_simple.hybrid_search(
                collection_name=collection,
                query='factuur',
                vectors=[],
                limit=20,
                hybrid_bm25_weight=1.0,  # keyword branch only
            )
            assert result_nl is not None
            simple_nl_ids = result_nl.ids[0]
            assert 'nl-factuur-singular' in simple_nl_ids
            assert 'nl-factuur-payment' in simple_nl_ids
            # The reported bug: plural-only KB document is missed by 'simple'.
            assert 'nl-facturen-plural' not in simple_nl_ids
            # Collection/tenant filter is applied by the FTS WHERE clause.
            assert 'other-col-factuur-sentinel' not in simple_nl_ids

            result_en = client_simple.hybrid_search(
                collection_name=collection,
                query='invoice',
                vectors=[],
                limit=20,
                hybrid_bm25_weight=1.0,
            )
            assert result_en is not None
            assert 'en-invoice-singular' in result_en.ids[0]
            assert 'en-invoices-plural' not in result_en.ids[0]
        finally:
            client_simple.close()

        # ---- Phase 2: switch to 'dutch' -> safe index rebuild --------------
        monkeypatch.setattr(pgv, 'PGVECTOR_TEXT_SEARCH_CONFIG', 'dutch')
        client_dutch = pgv.PgvectorClient()
        try:
            rebuilt_def = indexdef()
            assert extract_ts_config_from_indexdef(rebuilt_def) == 'dutch'
            assert index_valid()

            result_nl = client_dutch.hybrid_search(
                collection_name=collection,
                query='factuur',
                vectors=[],
                limit=20,
                hybrid_bm25_weight=1.0,
            )
            assert result_nl is not None
            dutch_nl_ids = result_nl.ids[0]
            # Same config on index and query now stems facturen/factuur together.
            assert 'nl-facturen-plural' in dutch_nl_ids
            assert 'nl-factuur-singular' in dutch_nl_ids
            assert 'nl-factuur-payment' in dutch_nl_ids
            assert 'other-col-factuur-sentinel' not in dutch_nl_ids

            # English corpus queried through the dutch config is not the point;
            # verify the english configuration rebuild path in a third phase.

            # ---- Vector branch still works alongside the FTS change --------
            vector_result = client_dutch.search(
                collection_name=collection,
                vectors=[_vector_for(0)],  # vector of nl-facturen-plural (index 0)
                limit=5,
            )
            assert vector_result is not None
            assert len(vector_result.ids[0]) >= 1
            assert vector_result.ids[0][0] == 'nl-facturen-plural'

            # Hybrid with a vector branch + keyword branch and a real weight
            # returns merged candidates through the unchanged merge routine.
            hybrid = client_dutch.hybrid_search(
                collection_name=collection,
                query='factuur',
                vectors=[_vector_for(0)],
                limit=10,
                hybrid_bm25_weight=0.5,
            )
            assert hybrid is not None
            assert len(hybrid.ids[0]) >= 1
            assert 'nl-facturen-plural' in hybrid.ids[0]
        finally:
            client_dutch.close()

        # ---- Phase 3: switch to 'english' for the English corpus -----------
        monkeypatch.setattr(pgv, 'PGVECTOR_TEXT_SEARCH_CONFIG', 'english')
        client_english = pgv.PgvectorClient()
        try:
            assert extract_ts_config_from_indexdef(indexdef()) == 'english'
            result_en = client_english.hybrid_search(
                collection_name=collection,
                query='invoice',
                vectors=[],
                limit=20,
                hybrid_bm25_weight=1.0,
            )
            assert result_en is not None
            assert 'en-invoices-plural' in result_en.ids[0]
            assert 'en-invoice-singular' in result_en.ids[0]
        finally:
            client_english.close()

        # ---- Phase 4: illegal-but-well-formed config is rejected and the
        # existing working index is left intact -----------------------------
        monkeypatch.setattr(pgv, 'PGVECTOR_TEXT_SEARCH_CONFIG', 'no_such_tsconfig_xyz')
        with pytest.raises(InvalidTextSearchConfig, match='not installed'):
            pgv.PgvectorClient()
        # Validation precedes the DROP/CREATE rebuild, so the english index
        # from phase 3 must still be present and valid.
        assert extract_ts_config_from_indexdef(indexdef()) == 'english'
        assert index_valid()
    finally:
        engine.dispose()


@pytest_integration
def test_illegal_config_name_rejected_before_db(monkeypatch):
    """Shape-invalid values are rejected by normalisation even before catalog."""
    from open_webui.retrieval.vector.dbs import pgvector as pgv

    monkeypatch.setattr(pgv, 'PGVECTOR_DB_URL', TEST_DSN)
    monkeypatch.setattr(pgv, 'PGVECTOR_TEXT_SEARCH_CONFIG', 'bad config!')
    with pytest.raises(InvalidTextSearchConfig):
        pgv.PgvectorClient()
