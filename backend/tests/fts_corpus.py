"""Fixed Dutch + English corpus for the pgvector FTS configuration comparison.

This corpus is intentionally small and hand-written so that the candidate sets
are deterministic and the stemming behaviour is obvious:

* Dutch invoice vocabulary uses the singular lemma ``factuur`` while the
  plural inflection is ``facturen`` (the exact case from the bug report: the
  knowledge base contains ``facturen`` and users query ``factuur``).
* English uses ``invoice`` / ``invoices``.

Every "plural-only" document contains the inflected form but NOT the bare
singular token, so the ``simple`` configuration (no stemming) and a language
configuration (Snowball stemming) produce observably different candidate sets.

Used by:
* ``scripts/compare_pgvector_fts_corpus.py`` (standalone SQL candidate-set
  comparison + report), and
* ``backend/tests/test_pgvector_fts_config.py`` (real PgvectorClient tests).
"""

from __future__ import annotations

from typing import Any

#: Logical collection/tenant boundary used in the production WHERE clause
#: (``document_chunk.collection_name = :collection_name``).
COLLECTION_NAME = 'fts-corpus-fixed'

#: Table used by the standalone comparison script (same FTS shape as
#: ``document_chunk`` but isolated from client test tables).
CORPUS_TABLE = 'fts_corpus_fixed'

FIXED_CORPUS: list[dict[str, str]] = [
    # ---- Dutch -----------------------------------------------------------
    {
        'id': 'nl-facturen-plural',
        'lang': 'nl',
        'topic': 'invoice',
        # Plural-only: contains 'facturen' but never the bare token 'factuur'.
        'text': (
            'Alle facturen van deze maand zijn verzonden naar de klanten. '
            'De facturen worden automatisch in de administratie geboekt.'
        ),
    },
    {
        'id': 'nl-factuur-singular',
        'lang': 'nl',
        'topic': 'invoice',
        'text': 'Deze factuur heeft een betalingstermijn van dertig dagen.',
    },
    {
        'id': 'nl-factuur-payment',
        'lang': 'nl',
        'topic': 'invoice',
        'text': 'De betaling van de factuur is ontvangen en de factuur is gemarkeerd als betaald.',
    },
    {
        'id': 'nl-kwartaalrapport',
        'lang': 'nl',
        'topic': 'report',
        'text': 'Het kwartaalrapport toont de omzet, de kosten en de prognose voor volgend kwartaal.',
    },
    {
        'id': 'nl-leveringen-plural',
        'lang': 'nl',
        'topic': 'delivery',
        # Another Dutch plural pair: 'leveringen' vs query 'levering'.
        'text': 'De leveringen voor volgende week zijn ingepland en de leverbonnen zijn onderweg.',
    },
    # ---- English ---------------------------------------------------------
    {
        'id': 'en-invoices-plural',
        'lang': 'en',
        'topic': 'invoice',
        # Plural-only: contains 'invoices' but never the bare token 'invoice'.
        'text': (
            'All invoices for this month have been sent to customers. '
            'The invoices are booked automatically in the ledger.'
        ),
    },
    {
        'id': 'en-invoice-singular',
        'lang': 'en',
        'topic': 'invoice',
        'text': 'This invoice has payment terms of thirty days.',
    },
    {
        'id': 'en-invoice-payment',
        'lang': 'en',
        'topic': 'invoice',
        'text': 'Payment of the invoice has been received and the invoice is marked as paid.',
    },
    {
        'id': 'en-quarterly-report',
        'lang': 'en',
        'topic': 'report',
        'text': 'The quarterly report shows revenue, costs and the forecast for next quarter.',
    },
    {
        'id': 'en-deliveries-plural',
        'lang': 'en',
        'topic': 'delivery',
        # Plural-only: 'deliveries' vs query 'delivery'.
        'text': 'The deliveries for next week are scheduled and will be dispatched on time.',
    },
]

#: Fixed queries. ``key_case`` marks the scenarios that must distinguish
#: ``simple`` from the language-specific configuration.
FIXED_QUERIES: list[dict[str, Any]] = [
    {
        'qid': 'q-nl-factuur',
        'lang': 'nl',
        'query': 'factuur',
        'key_case': True,
        # The reported production bug: singular query vs plural KB wording.
        'plural_only_doc': 'nl-facturen-plural',
        'language_config': 'dutch',
        'simple_expected': ['nl-factuur-singular', 'nl-factuur-payment'],
        'language_expected': [
            'nl-facturen-plural',
            'nl-factuur-singular',
            'nl-factuur-payment',
        ],
    },
    {
        'qid': 'q-nl-facturen',
        'lang': 'nl',
        'query': 'facturen',
        'key_case': False,
        'plural_only_doc': 'nl-facturen-plural',
        'language_config': 'dutch',
        'simple_expected': ['nl-facturen-plural'],
        'language_expected': [
            'nl-facturen-plural',
            'nl-factuur-singular',
            'nl-factuur-payment',
        ],
    },
    {
        'qid': 'q-nl-levering',
        'lang': 'nl',
        'query': 'levering',
        'key_case': False,
        'plural_only_doc': 'nl-leveringen-plural',
        'language_config': 'dutch',
        'simple_expected': [],
        'language_expected': ['nl-leveringen-plural'],
    },
    {
        'qid': 'q-en-invoice',
        'lang': 'en',
        'query': 'invoice',
        'key_case': True,
        'plural_only_doc': 'en-invoices-plural',
        'language_config': 'english',
        'simple_expected': ['en-invoice-singular', 'en-invoice-payment'],
        'language_expected': [
            'en-invoices-plural',
            'en-invoice-singular',
            'en-invoice-payment',
        ],
    },
    {
        'qid': 'q-en-invoices',
        'lang': 'en',
        'query': 'invoices',
        'key_case': False,
        'plural_only_doc': 'en-invoices-plural',
        'language_config': 'english',
        'simple_expected': ['en-invoices-plural'],
        'language_expected': [
            'en-invoices-plural',
            'en-invoice-singular',
            'en-invoice-payment',
        ],
    },
    {
        'qid': 'q-en-delivery',
        'lang': 'en',
        'query': 'delivery',
        'key_case': False,
        'plural_only_doc': 'en-deliveries-plural',
        'language_config': 'english',
        'simple_expected': [],
        'language_expected': ['en-deliveries-plural'],
    },
]

#: Configurations compared by the candidate-set report.
COMPARED_CONFIGS = ('simple', 'dutch', 'english')

#: Candidate query shaped exactly like the keyword branch of
#: ``PgvectorClient.hybrid_search`` (with the table name and the validated
#: configuration literal substituted). Returns ordered candidate ids plus rank.
CANDIDATE_QUERY_TEMPLATE = """
    WITH fts_query AS (
        SELECT plainto_tsquery('{config}', :query) AS query
    )
    SELECT
        {table}.id AS id,
        {table}.text AS text,
        ts_rank_cd(
            to_tsvector('{config}', coalesce({table}.text, '')),
            fts_query.query
        ) AS rank
    FROM {table}, fts_query
    WHERE {table}.collection_name = :collection_name
      AND to_tsvector('{config}', coalesce({table}.text, '')) @@ fts_query.query
    ORDER BY rank DESC
    LIMIT :limit
"""

CREATE_TABLE_SQL = """
    CREATE TABLE {table} (
        id TEXT PRIMARY KEY,
        collection_name TEXT NOT NULL,
        lang TEXT NOT NULL,
        text TEXT NOT NULL
    )
"""

INSERT_ROW_SQL = """
    INSERT INTO {table} (id, collection_name, lang, text)
    VALUES (:id, :collection_name, :lang, :text)
"""

CREATE_FTS_INDEX_SQL = """
    CREATE INDEX {index}
    ON {table}
    USING GIN (to_tsvector('{config}', coalesce(text, '')))
"""


def candidate_query_sql(table: str, config: str) -> str:
    """Render the production-shaped keyword candidate query."""
    return CANDIDATE_QUERY_TEMPLATE.format(table=table, config=config)


def fts_index_name(table: str, config: str) -> str:
    """Deterministic index name for a table/config pair."""
    safe_config = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in config)
    return f'idx_{table}_fts_{safe_config}'
