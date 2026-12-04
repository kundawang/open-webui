#!/usr/bin/env python3
"""Compare pgvector hybrid-search keyword candidate sets across PostgreSQL
text search configurations using a fixed Dutch + English corpus.

This is the verification companion for the configurable
``PGVECTOR_TEXT_SEARCH_CONFIG`` feature. It runs the *exact* keyword-branch
SQL shape used by ``PgvectorClient.hybrid_search`` against the fixed corpus in
``backend/tests/fts_corpus.py`` for the ``simple``, ``dutch`` and ``english``
configurations, then reports the ordered candidate sets and checks the
stemming scenarios from the task:

* Dutch KB wording ``facturen`` (plural) must be reachable for the query
  ``factuur`` (singular) only when a stemming configuration (``dutch``) is
  used; ``simple`` misses the plural-only document.
* English ``invoices`` vs ``invoice`` behaves analogously with ``english``.

The script only exercises the keyword (FTS) branch. The vector branch,
collection/tenant filtering and citation construction are unchanged by the
feature and are covered by ``backend/tests/test_pgvector_fts_config.py``.

Usage:
    python scripts/compare_pgvector_fts_corpus.py \
        --dsn 'postgresql+psycopg://owui@127.0.0.1:55433/owui502'

Exit code is non-zero if any encoded candidate-set expectation fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / 'backend' / 'tests'
sys.path.insert(0, str(TESTS_DIR))

import fts_corpus as corpus  # noqa: E402


def normalize_dsn(dsn: str) -> str:
    """Default the bare ``postgresql://`` scheme to the psycopg v3 driver."""
    if dsn.startswith('postgresql://'):
        return 'postgresql+psycopg://' + dsn[len('postgresql://') :]
    return dsn


def fetch_stem_evidence(conn, configs: list[str]) -> dict[str, dict[str, str]]:
    words = [
        ('nl', 'factuur'),
        ('nl', 'facturen'),
        ('nl', 'levering'),
        ('nl', 'leveringen'),
        ('en', 'invoice'),
        ('en', 'invoices'),
        ('en', 'delivery'),
        ('en', 'deliveries'),
    ]
    evidence: dict[str, dict[str, str]] = {}
    for lang, word in words:
        per_config: dict[str, str] = {}
        for config in configs:
            tsvector = conn.execute(
                text(f"SELECT to_tsvector('{config}', :word)::text"),
                {'word': word},
            ).scalar()
            per_config[config] = tsvector or ''
        evidence[f'{lang}:{word}'] = per_config
    return evidence


def run_matrix(dsn: str, limit: int) -> dict[str, Any]:
    engine = create_engine(normalize_dsn(dsn), pool_pre_ping=True)
    configs = list(corpus.COMPARED_CONFIGS)
    table = corpus.CORPUS_TABLE
    results: dict[str, Any] = {
        'generated_at_utc': dt.datetime.now(dt.UTC).isoformat(),
        'dsn_target': _safe_dsn_target(dsn),
        'postgres_version': None,
        'configs': configs,
        'corpus': corpus.FIXED_CORPUS,
        'stem_evidence': {},
        'queries': [],
        'verdict': {'passed': [], 'failed': []},
    }

    with engine.begin() as conn:
        results['postgres_version'] = conn.execute(text('SELECT version()')).scalar()

        # Deterministic rebuild of the fixed corpus table.
        conn.execute(text(f'DROP TABLE IF EXISTS {table}'))
        conn.execute(text(corpus.CREATE_TABLE_SQL.format(table=table)))
        for row in corpus.FIXED_CORPUS:
            conn.execute(
                text(corpus.INSERT_ROW_SQL.format(table=table)),
                {
                    'id': row['id'],
                    'collection_name': corpus.COLLECTION_NAME,
                    'lang': row['lang'],
                    'text': row['text'],
                },
            )

        results['stem_evidence'] = fetch_stem_evidence(conn, configs)

        for config in configs:
            index_name = corpus.fts_index_name(table, config)
            conn.execute(text(f'DROP INDEX IF EXISTS {index_name}'))
            conn.execute(text(corpus.CREATE_FTS_INDEX_SQL.format(index=index_name, table=table, config=config)))

        for query_spec in corpus.FIXED_QUERIES:
            qid = query_spec['qid']
            query_text = query_spec['query']
            per_config: dict[str, list[dict[str, Any]]] = {}
            for config in configs:
                sql = corpus.candidate_query_sql(table, config)
                rows = (
                    conn.execute(
                        text(sql),
                        {
                            'query': query_text,
                            'collection_name': corpus.COLLECTION_NAME,
                            'limit': limit,
                        },
                    )
                    .mappings()
                    .all()
                )
                per_config[config] = [{'id': row['id'], 'rank': float(row['rank'] or 0.0)} for row in rows]

            query_result = {
                'qid': qid,
                'lang': query_spec['lang'],
                'query': query_text,
                'key_case': query_spec['key_case'],
                'plural_only_doc': query_spec['plural_only_doc'],
                'language_config': query_spec['language_config'],
                'candidates': per_config,
                'expectations': {
                    'simple': query_spec['simple_expected'],
                    'language': query_spec['language_expected'],
                },
                'checks': {},
            }

            simple_ids = [c['id'] for c in per_config['simple']]
            lang_cfg = query_spec['language_config']
            lang_ids = [c['id'] for c in per_config[lang_cfg]]

            # The task asks to compare candidate SETS; rank ordering is recorded
            # separately in the tables above (ts_rank_cd orders ties/term counts).
            simple_set = set(simple_ids)
            lang_set = set(lang_ids)
            expected_simple = set(query_spec['simple_expected'])
            expected_language = set(query_spec['language_expected'])
            plural_doc = query_spec['plural_only_doc']

            checks: dict[str, bool] = {}
            checks['simple_set_matches_expected'] = simple_set == expected_simple
            checks['language_set_matches_expected'] = lang_set == expected_language
            checks['stemming_changes_candidate_set'] = simple_set != lang_set
            checks['language_config_recalls_plural_doc'] = plural_doc in lang_set
            if query_spec['key_case']:
                # Headline bug scenario: for the singular query the no-stemming
                # default must miss the plural-only KB document, while the
                # language configuration must return it.
                checks['simple_misses_plural_doc'] = plural_doc not in simple_set
                checks['language_recalls_plural_doc'] = plural_doc in lang_set

            query_result['checks'] = checks
            for check_name, ok in checks.items():
                bucket = results['verdict']['passed'] if ok else results['verdict']['failed']
                bucket.append(f'{qid}:{check_name}')

            results['queries'].append(query_result)

    engine.dispose()
    return results


def _safe_dsn_target(dsn: str) -> str:
    """Return scheme/host/db without credentials for the report."""
    try:
        from urllib.parse import urlparse

        parsed = urlparse(normalize_dsn(dsn))
        return f'{parsed.scheme}://{parsed.hostname or "?"}:{parsed.port or "?"}/{(parsed.path or "/").lstrip("/")}'
    except Exception:
        return 'unparseable-dsn'


def render_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append('# pgvector FTS configuration — fixed corpus candidate-set comparison')
    lines.append('')
    lines.append(f'- Generated (UTC): {results["generated_at_utc"]}')
    lines.append(f'- Target: `{results["dsn_target"]}`')
    lines.append(f'- PostgreSQL: {results["postgres_version"]}')
    lines.append(f'- Configurations compared: `{"`, `".join(results["configs"])}`')
    lines.append(
        f'- Corpus: {len(results["corpus"])} fixed documents '
        f'({sum(1 for d in results["corpus"] if d["lang"] == "nl")} Dutch, '
        f'{sum(1 for d in results["corpus"] if d["lang"] == "en")} English)'
    )
    lines.append('')
    lines.append('## Stemming evidence (`to_tsvector`)')
    lines.append('')
    lines.append('| word | simple | dutch | english |')
    lines.append('|---|---|---|---|')
    for word_key, per_config in results['stem_evidence'].items():
        lines.append(
            f'| `{word_key}` | `{per_config["simple"]}` | `{per_config["dutch"]}` | `{per_config["english"]}` |'
        )
    lines.append('')
    lines.append('## Candidate sets per fixed query')
    lines.append('')
    for q in results['queries']:
        lines.append(
            f'### {q["qid"]} — {q["lang"]} query `{q["query"]}`' + ('  *(key scenario)*' if q['key_case'] else '')
        )
        lines.append('')
        lines.append(f'Plural-only document: `{q["plural_only_doc"]}`; language config: `{q["language_config"]}`')
        lines.append('')
        lines.append('| config | ordered candidate ids (rank) |')
        lines.append('|---|---|')
        for config in results['configs']:
            candidates = q['candidates'][config]
            rendered = ', '.join(f'`{c["id"]}` ({c["rank"]:.4f})' for c in candidates) or '_(none)_'
            lines.append(f'| `{config}` | {rendered} |')
        lines.append('')
        checks = q['checks']
        lines.append(
            '- `simple` candidate **set** equals encoded expectation: '
            f'{"PASS" if checks["simple_set_matches_expected"] else "FAIL"}'
        )
        lines.append(
            f'- `{q["language_config"]}` candidate **set** equals encoded expectation: '
            f'{"PASS" if checks["language_set_matches_expected"] else "FAIL"}'
        )
        lines.append(
            f'- candidate sets differ between `simple` and `{q["language_config"]}`: '
            f'{"yes" if checks["stemming_changes_candidate_set"] else "no"}'
        )
        lines.append(
            f'- `{q["language_config"]}` recalls plural-only doc '
            f'`{q["plural_only_doc"]}`: '
            f'{"PASS" if checks["language_config_recalls_plural_doc"] else "FAIL"}'
        )
        if q['key_case']:
            lines.append(
                f'- `simple` misses plural-only doc `{q["plural_only_doc"]}` '
                '(the reported no-stemming bug reproduced): '
                f'{"PASS" if checks["simple_misses_plural_doc"] else "FAIL"}'
            )
            lines.append(
                f'- `{q["language_config"]}` returns plural-only doc for the singular query: '
                f'{"PASS (stemming fixes recall)" if checks["language_recalls_plural_doc"] else "FAIL"}'
            )
        lines.append('')
    verdict = results['verdict']
    lines.append('## Verdict')
    lines.append('')
    lines.append(f'- Checks passed: **{len(verdict["passed"])}**')
    lines.append(f'- Checks failed: **{len(verdict["failed"])}**')
    if verdict['failed']:
        lines.append('')
        lines.append('Failed checks:')
        for item in verdict['failed']:
            lines.append(f'  - `{item}`')
    else:
        lines.append('')
        lines.append(
            'All fixed-corpus expectations hold: `simple` reproduces the '
            'no-stemming miss (`factuur` vs `facturen`, `invoice` vs '
            '`invoices`), while `dutch`/`english` index and query with '
            'the same stemming configuration and return the inflected '
            'documents. The vector branch, collection/tenant filtering '
            'and citation construction are unchanged.'
        )
    lines.append('')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--dsn',
        default=__import__('os').getenv('FTS_CORPUS_DSN', 'postgresql+psycopg://localhost:5432/openwebui'),
        help='SQLAlchemy DSN for the verification PostgreSQL database (env FTS_CORPUS_DSN).',
    )
    parser.add_argument(
        '--out-dir',
        default=str(REPO_ROOT / 'artifacts' / 'fts-corpus-comparison'),
        help='Directory for candidate_sets.json and COMPARISON.md.',
    )
    parser.add_argument('--limit', type=int, default=50, help='Max candidates per query.')
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'[fts-corpus] connecting to {_safe_dsn_target(args.dsn)} ...')
    results = run_matrix(args.dsn, limit=args.limit)

    json_path = out_dir / 'candidate_sets.json'
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    md_path = out_dir / 'COMPARISON.md'
    md_path.write_text(render_markdown(results), encoding='utf-8')

    # Console summary of the two headline scenarios.
    for q in results['queries']:
        if q['key_case']:
            simple_ids = [c['id'] for c in q['candidates']['simple']]
            lang_ids = [c['id'] for c in q['candidates'][q['language_config']]]
            print(f'[fts-corpus] {q["qid"]} query={q["query"]!r} simple={simple_ids} {q["language_config"]}={lang_ids}')

    failed = results['verdict']['failed']
    print(f'[fts-corpus] report written to {md_path}')
    print(f'[fts-corpus] checks passed={len(results["verdict"]["passed"])} failed={len(failed)}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
