"""Dense + BM25 sparse hybrid first-stage retrieval for external Qdrant sources.

The external Qdrant provider in :mod:`open_webui.retrieval.external` historically ran a
single dense ``query_points`` call per query. External collections that also expose a named
sparse vector populated with BM25 weights (for example the ``Qdrant/bm25`` sparse embedding
pipeline) can opt into a two-route first stage:

* the dense route uses the Open WebUI embedding vector on the configured dense field;
* the sparse route sends a BM25-style sparse query vector on the configured sparse field;
* the two ranked lists are fused with Reciprocal Rank Fusion (RRF), keyed by the Qdrant
  point id, so a chunk keeps its original identity, payload, permission boundary and
  citable metadata.

The sparse branch is best-effort. A collection without a sparse index (Qdrant rejects the
unknown named vector), a branch timeout or any other sparse failure is classified and the
retrieval degrades to the original dense-only ranking. Hybrid retrieval is opt-in per
collection; the default path is unchanged.

This module is intentionally dependency-light (the ``qdrant_client`` models are imported
lazily) so the fusion/tokenization logic is straightforward to unit test with fixed routes.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger(__name__)

HYBRID_FUSION_RRF = 'rrf'
SUPPORTED_FUSIONS = (HYBRID_FUSION_RRF,)

DEFAULT_RRF_K = 60
MIN_RRF_K = 1
MAX_RRF_K = 100_000

DEFAULT_SPARSE_TIMEOUT_SECONDS = 10.0
MIN_SPARSE_TIMEOUT_SECONDS = 0.1
MAX_SPARSE_TIMEOUT_SECONDS = 120.0

# Failure reason codes surfaced in logs and (optionally) chunk metadata.
SPARSE_FAILURE_TIMEOUT = 'timeout'
SPARSE_FAILURE_INDEX_MISSING = 'sparse_index_missing'
SPARSE_FAILURE_ROUTE_ERROR = 'sparse_route_error'
CONFIG_ERROR_SPARSE_FIELD_REQUIRED = 'sparse_vector_field_required'
CONFIG_ERROR_UNSUPPORTED_FUSION = 'unsupported_fusion'

# Mirrors fastembed's SimpleTokenizer and Qdrant's default word tokenizer: lowercase
# word runs. Punctuation (including the '-' in an identifier like ``ERR-042``) separates
# tokens, so the identifier contributes the ``err`` and ``042`` terms.
_WORD_TOKEN_RE = re.compile(r'\w+', re.UNICODE)

# Conservative shape for a Qdrant named vector field used as ``using=``.
SPARSE_FIELD_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]{0,127}$')


def coerce_bool(value: Any) -> bool:
    """Coerce form/JSON/config values to a boolean without accepting arbitrary truthy strings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'on', 'enabled'}
    return bool(value)


def coerce_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        result = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, result))


def coerce_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return max(minimum, min(maximum, result))


def valid_sparse_field_name(field_name: str) -> bool:
    return bool(field_name) and bool(SPARSE_FIELD_RE.match(field_name))


@dataclass(frozen=True)
class QdrantHybridConfig:
    """Per-collection hybrid settings parsed from ``knowledge.meta.external.source.config``."""

    enabled: bool = False
    sparse_vector_field: Optional[str] = None
    fusion: str = HYBRID_FUSION_RRF
    rrf_k: int = DEFAULT_RRF_K
    sparse_timeout: float = DEFAULT_SPARSE_TIMEOUT_SECONDS
    # Set when ``hybrid_enabled`` is on but the configuration is unusable; the caller
    # then falls back to the dense path with this reason.
    config_error: Optional[str] = None

    @classmethod
    def from_source_config(cls, config: Optional[dict]) -> QdrantHybridConfig:
        config = config or {}
        if not coerce_bool(config.get('hybrid_enabled', False)):
            return cls(enabled=False)

        raw_field = config.get('sparse_vector_field')
        field_name = raw_field.strip() if isinstance(raw_field, str) else None
        if not field_name or not valid_sparse_field_name(field_name):
            return cls(
                enabled=True,
                sparse_vector_field=field_name if field_name and valid_sparse_field_name(field_name) else None,
                config_error=CONFIG_ERROR_SPARSE_FIELD_REQUIRED,
            )

        fusion = str(config.get('fusion') or HYBRID_FUSION_RRF).strip().lower()
        if fusion not in SUPPORTED_FUSIONS:
            return cls(
                enabled=True,
                sparse_vector_field=field_name,
                fusion=fusion,
                config_error=f'{CONFIG_ERROR_UNSUPPORTED_FUSION}:{fusion}',
            )

        return cls(
            enabled=True,
            sparse_vector_field=field_name,
            fusion=fusion,
            rrf_k=coerce_int(config.get('rrf_k'), DEFAULT_RRF_K, MIN_RRF_K, MAX_RRF_K),
            sparse_timeout=coerce_float(
                config.get('sparse_timeout'),
                DEFAULT_SPARSE_TIMEOUT_SECONDS,
                MIN_SPARSE_TIMEOUT_SECONDS,
                MAX_SPARSE_TIMEOUT_SECONDS,
            ),
        )


def tokenize_bm25_query(query: str) -> list[str]:
    """Word-tokenize a query the same way the common Qdrant BM25 sparse pipelines do."""
    return _WORD_TOKEN_RE.findall((query or '').lower())


def _fnv1a32(token: str) -> int:
    """Stable 32-bit fallback hash when ``mmh3`` is unavailable (cross-process stable)."""
    digest = 0x811C9DC5
    for byte in token.encode('utf-8'):
        digest ^= byte
        digest = (digest * 0x01000193) & 0xFFFFFFFF
    return digest


def token_index(token: str) -> int:
    """Map a token to a Qdrant sparse-vector index.

    Prefers ``mmh3.hash`` (absolute value), the mapping used by the official
    ``Qdrant/bm25`` sparse embedding, so query vectors align with collections built
    by that pipeline. Falls back to a stable FNV-1a hash if mmh3 is not installed.
    """
    try:
        import mmh3  # type: ignore

        return abs(mmh3.hash(token))
    except ImportError:
        return _fnv1a32(token)


def bm25_query_sparse_vector(query: str) -> tuple[list[int], list[float]]:
    """Build ``(indices, values)`` for a BM25 sparse query.

    Query-side BM25 needs no corpus statistics: the sparse index applies IDF (Qdrant's
    ``modifier="idf"``) and every query term gets weight ``1.0``, matching the
    ``Qdrant/bm25`` ``query_embed`` convention. Repeated terms collapse to one index.
    """
    indices: list[int] = []
    seen: set[int] = set()
    for token in dict.fromkeys(tokenize_bm25_query(query)):
        index = token_index(token)
        if index in seen:
            continue
        seen.add(index)
        indices.append(index)
    return indices, [1.0] * len(indices)


def build_qdrant_sparse_query(query: str):
    """Construct a ``qdrant_client.http.models.SparseVector`` for the BM25 route."""
    from qdrant_client.http import models

    indices, values = bm25_query_sparse_vector(query)
    return models.SparseVector(indices=indices, values=values)


@dataclass
class RouteHit:
    """One ranked fragment from a single retrieval route.

    ``identity`` is the stable Qdrant point id (the chunk's original identity);
    ``chunk`` is the normalized result dict handed to the rest of Open WebUI.
    """

    identity: str
    chunk: dict[str, Any]
    rank: int  # 0-based position within the route's response
    score: float
    route: str  # 'dense' or 'sparse'


@dataclass
class FusedHit:
    identity: str
    chunk: dict[str, Any]
    rrf_score: float
    routes: list[str] = field(default_factory=list)
    best_rank: int = 0
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None


def reciprocal_rank_fuse(
    routes: Sequence[Sequence[RouteHit]],
    rrf_k: int = DEFAULT_RRF_K,
    weights: Optional[Sequence[float]] = None,
) -> list[FusedHit]:
    """Fuse ranked routes with Reciprocal Rank Fusion, keyed by point identity.

    ``RRF(d) = sum_routes weight / (rrf_k + rank + 1)`` with 0-based ranks (so the top
    hit contributes ``1 / (rrf_k + 1)``). Native route scores are deliberately not mixed:
    dense cosine and BM25 scores live on incomparable scales.

    The returned chunk is the one from the first route containing the identity; callers
    pass routes dense-first so the dense normalization/citation payload wins for overlap.
    Ordering is deterministic: RRF score, number of routes, dense rank, sparse rank,
    best rank, then identity.
    """
    if weights is not None and len(weights) != len(routes):
        raise ValueError('weights length must match routes length')
    if rrf_k < 1:
        raise ValueError('rrf_k must be >= 1')

    fused: dict[str, FusedHit] = {}
    scores: dict[str, float] = {}

    for route_index, hits in enumerate(routes):
        route_name = hits[0].route if hits else ('dense' if route_index == 0 else 'sparse')
        weight = float(weights[route_index]) if weights is not None else 1.0
        for hit in hits:
            contribution = weight / (rrf_k + hit.rank + 1)
            entry = fused.get(hit.identity)
            if entry is None:
                entry = FusedHit(
                    identity=hit.identity,
                    chunk=hit.chunk,
                    rrf_score=0.0,
                    routes=[route_name],
                    best_rank=hit.rank,
                    **({'dense_rank': hit.rank} if route_name == 'dense' else {}),
                    **({'sparse_rank': hit.rank} if route_name == 'sparse' else {}),
                )
                fused[hit.identity] = entry
                scores[hit.identity] = contribution
            else:
                scores[hit.identity] = scores.get(hit.identity, 0.0) + contribution
                if route_name not in entry.routes:
                    entry.routes.append(route_name)
                entry.best_rank = min(entry.best_rank, hit.rank)
                if route_name == 'dense':
                    entry.dense_rank = hit.rank if entry.dense_rank is None else min(entry.dense_rank, hit.rank)
                elif route_name == 'sparse':
                    entry.sparse_rank = hit.rank if entry.sparse_rank is None else min(entry.sparse_rank, hit.rank)

    for identity, entry in fused.items():
        entry.rrf_score = scores[identity]

    return sorted(
        fused.values(),
        key=lambda entry: (
            -entry.rrf_score,
            -len(entry.routes),
            entry.dense_rank if entry.dense_rank is not None else 10**9,
            entry.sparse_rank if entry.sparse_rank is not None else 10**9,
            entry.best_rank,
            entry.identity,
        ),
    )


def classify_sparse_failure(exc: BaseException) -> str:
    """Map a sparse-branch exception to an explicit fallback reason code."""
    name = type(exc).__name__
    message = str(exc).lower()

    status = getattr(exc, 'status_code', None)
    if status is None:
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', None)

    timeout_markers = ('timeout', 'timed out', 'deadline exceeded')
    if isinstance(exc, TimeoutError) or any(marker in f'{name.lower()} {message}' for marker in timeout_markers):
        return SPARSE_FAILURE_TIMEOUT

    missing_index_markers = (
        'vector with name',
        'unknown vector',
        'vector not found',
        'sparse vector',
        'sparse index',
        'does not exist',
        'not found',
    )
    vector_context_markers = ('vector', 'sparse', 'field', 'index', 'collection')
    if status in (400, 404) or (
        any(marker in message for marker in missing_index_markers)
        and any(marker in message for marker in vector_context_markers)
    ):
        return SPARSE_FAILURE_INDEX_MISSING

    return SPARSE_FAILURE_ROUTE_ERROR
