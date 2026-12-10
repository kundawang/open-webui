"""PostgreSQL full-text search configuration selection for the pgvector backend.

The keyword branch of :class:`open_webui.retrieval.vector.dbs.pgvector.PgvectorClient`
builds a GIN expression index on ``to_tsvector(<config>, coalesce(text, ''))``
and runs the matching query with ``plainto_tsquery(<config>, ...)`` and
``to_tsvector(<config>, ...)``. The *same* text search configuration must be
used for the index and the query; otherwise the expression index cannot be used
and stemming/tokenization diverge between indexing and search.

The historical default ``simple`` configuration only splits text into tokens
and does not stem, so a Dutch knowledge base containing ``facturen`` (plural
invoices) is not matched by a query for ``factuur`` (singular). Choosing a
language configuration shipped with PostgreSQL (for example ``dutch`` or
``english``) applies the bundled Snowball stemmer on both the index and query
side.
"""

from __future__ import annotations

import re

#: Configuration used when PGVECTOR_TEXT_SEARCH_CONFIG is unset/empty. This is
#: the historical behaviour of the pgvector keyword branch.
DEFAULT_TEXT_SEARCH_CONFIG = 'simple'

#: Text search configurations created by ``initdb`` in every PostgreSQL
#: cluster (core ``pg_ts_config`` entries backed by the Snowball stemmer
#: dictionaries shipped under ``share/tsearch_data``). These are the
#: out-of-the-box choices an administrator can select without installing
#: additional packages. ``simple`` is the locale-independent configuration.
BUILTIN_TEXT_SEARCH_CONFIGS: tuple[str, ...] = (
    'simple',
    'arabic',
    'armenian',
    'basque',
    'catalan',
    'danish',
    'dutch',
    'english',
    'finnish',
    'french',
    'german',
    'greek',
    'hindi',
    'hungarian',
    'indonesian',
    'irish',
    'italian',
    'lithuanian',
    'nepali',
    'norwegian',
    'portuguese',
    'romanian',
    'russian',
    'spanish',
    'swedish',
    'tamil',
    'turkish',
    'yiddish',
)

# A text search configuration name is a single SQL identifier in
# ``pg_ts_config.cfgname``. Restrict accepted values to a conservative safe
# alphabet so the validated name can be embedded into DDL/SQL string literals
# without any injection risk.
_CONFIG_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

# Matches the configuration literal in ``pg_get_indexdef`` output for the GIN
# expression index. Observed forms include:
#   CREATE INDEX ... USING gin (to_tsvector('dutch'::regconfig, COALESCE(text, '')))
#   CREATE INDEX ... USING gin (to_tsvector('simple', coalesce(text, '')))
_TS_VECTOR_CONFIG_RE = re.compile(
    r"to_tsvector\s*\(\s*'(?P<cfg>(?:[^']|'')*)'(?:\s*::\s*regconfig)?",
    re.IGNORECASE,
)


class InvalidTextSearchConfig(ValueError):
    """Raised when a configured PostgreSQL text search configuration is illegal or unavailable."""


def normalize_text_search_config(value: str | None) -> str:
    """Return the canonical text search configuration name for *value*.

    * ``None`` or an empty/whitespace-only string yields :data:`DEFAULT_TEXT_SEARCH_CONFIG`
      (``simple``), preserving the historical default.
    * Values must be safe SQL identifiers (letters/digits/underscore, starting
      with a letter or underscore); anything else raises
      :class:`InvalidTextSearchConfig`.
    * Built-in configuration names are accepted case-insensitively and
      canonicalised to the lower-case names stored in ``pg_ts_config``.
    * Other (e.g. administrator-created) configuration names are returned
      verbatim; availability in the target database is checked separately by
      :func:`validate_text_search_config_available`.
    """
    if value is None:
        return DEFAULT_TEXT_SEARCH_CONFIG

    name = str(value).strip()
    if not name:
        return DEFAULT_TEXT_SEARCH_CONFIG

    if not _CONFIG_NAME_RE.match(name):
        raise InvalidTextSearchConfig(
            f'Invalid PostgreSQL text search configuration {value!r}: '
            'the value must be a single SQL identifier containing only letters, '
            'digits and underscores (starting with a letter or underscore). '
            "Use a supported configuration such as 'simple', 'dutch' or 'english'."
        )

    canonical = name.lower()
    if canonical in BUILTIN_TEXT_SEARCH_CONFIGS:
        return canonical

    return name


def quote_text_search_config(name: str | None) -> str:
    """Render a (normalised) configuration name as a safe SQL string literal.

    The name is normalised and shape-validated first; single quotes are also
    doubled as defence in depth. The returned value is suitable for embedding
    in ``to_tsvector('<cfg>', ...)`` / ``plainto_tsquery('<cfg>', ...)`` and
    in index DDL.
    """
    normalized = normalize_text_search_config(name)
    return "'" + normalized.replace("'", "''") + "'"


def extract_ts_config_from_indexdef(indexdef: str | None) -> str | None:
    """Extract the tsconfig literal used by a ``to_tsvector('<cfg>', ...)`` index.

    Returns ``None`` when *indexdef* is empty or does not contain a
    recognisable ``to_tsvector`` configuration literal.
    """
    if not indexdef:
        return None

    match = _TS_VECTOR_CONFIG_RE.search(indexdef)
    if match is None:
        return None

    # Undo SQL string-literal escaping (doubled single quotes).
    return match.group('cfg').replace("''", "'")


def list_available_text_search_configs(session) -> list[str]:
    """Return the text search configurations installed in the current database.

    *session* may be any SQLAlchemy session/connection-like object exposing
    ``execute``.
    """
    from sqlalchemy import text

    result = session.execute(text('SELECT cfgname FROM pg_ts_config ORDER BY cfgname'))
    return [str(row[0]) for row in result.all()]


def validate_text_search_config_available(session, name: str | None) -> str:
    """Validate that *name* is an installed text search configuration.

    Returns the canonical configuration name as stored in ``pg_ts_config``.
    Raises :class:`InvalidTextSearchConfig` (listing the available
    configurations) when the value is malformed or not installed in the
    target database. This is the authoritative "supported configuration" check
    performed while the pgvector client initialises.
    """
    normalized = normalize_text_search_config(name)
    available = list_available_text_search_configs(session)

    if normalized in available:
        return normalized

    # Tolerate case differences for configurations created with quoted names.
    case_insensitive = {cfg.lower(): cfg for cfg in available}
    if normalized.lower() in case_insensitive:
        return case_insensitive[normalized.lower()]

    raise InvalidTextSearchConfig(
        f'PostgreSQL text search configuration {normalized!r} is not installed '
        'in the pgvector database. Available configurations: '
        f'{", ".join(available)}. Set PGVECTOR_TEXT_SEARCH_CONFIG to one of '
        "these values (for example 'simple', 'dutch' or 'english'); leave it "
        "unset to keep the default 'simple' configuration."
    )
