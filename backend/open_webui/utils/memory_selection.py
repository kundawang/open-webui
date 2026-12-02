"""Budget-aware selection of complete memory entries for model context.

The previous recall path rendered every gathered memory as a ``- label`` line,
sorted the lines case-insensitively by text and sliced the assembled block with
``str[:char_limit]``. That had two failure modes:

1. Lexicographic order overrode the fixed memory-type priority and the
   retrieval relevance, so a high-relevance fact could be pushed past the cut.
2. Character slicing could stop in the middle of a memory line, sending a
   half-written fact to the model.

This module replaces that with a small, deterministic selection pipeline:

* candidates are ranked by a **fixed type priority** (explicit ``user`` memories
  first, then ``context``) and then by **retrieval relevance** (higher score
  first), with recency/id as stable tie-breakers;
* the same memory arriving from several sources (full user list, path
  neighborhood, vector retrieval) is deduplicated by memory id, falling back to
  a normalized content fingerprint;
* path labels (``path: content``) are preserved on every rendered line;
* entries are admitted **whole** under a total token budget plus controllable
  per-category quotas (user explicit memories vs relevant context);
* an entry that does not fit is discarded entirely and recorded in a
  :class:`DropRecord` with a machine-readable reason, so callers can log and
  observe why a fact never reached the model.

The module depends only on the Python standard library and accepts an injectable
token counter, which makes the ordering and budget math testable with fixed
token counts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import ceil
from typing import Any, Callable, Iterable, Sequence

# ── Stable drop reasons (part of the observable contract) ────────────────────
DROP_EMPTY = 'empty_entry'
DROP_DUPLICATE = 'duplicate'
DROP_QUOTA = 'category_quota_exceeded'
DROP_BUDGET = 'token_budget_exceeded'

# ── Render sections, in the fixed order shown to the model ───────────────────
SECTION_USER = 'user'
SECTION_NEIGHBORHOOD = 'neighborhood'
SECTION_CONTEXT = 'context'

SECTION_TITLES: dict[str, str] = {
    SECTION_USER: 'User Memory',
    SECTION_NEIGHBORHOOD: 'Memory Neighborhood',
    SECTION_CONTEXT: 'Relevant Context',
}

# Fixed type priority: the smaller the rank, the earlier the entry is considered.
# Explicit memories about the user always outrank retrieved contextual memory.
TYPE_PRIORITY: dict[str, int] = {
    'user': 0,
    'context': 1,
}

DEFAULT_USER_TOKEN_BUDGET = 1000
DEFAULT_CONTEXT_TOKEN_BUDGET = 1600
DEFAULT_TOTAL_TOKEN_BUDGET = 2400

TokenCounter = Callable[[str], int]

_CJK_RANGES = (
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x20000, 0x2A6DF),  # CJK Extension B
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0xAC00, 0xD7AF),  # Hangul Syllables
)

_WORD_RE = re.compile(r'[a-z0-9]+')
_WS_RE = re.compile(r'\s+')
# Edge punctuation/whitespace only (CJK ideographs are word characters in the
# unicode regex, so Chinese memory text is preserved); internal punctuation
# still separates genuinely different memories.
_EDGE_NOISE_RE = re.compile(r'^[\s\W_]+|[\s\W_]+$')


def content_fingerprint(text: str) -> str:
    """Normalized identity for an id-less memory: casefold, collapse whitespace,
    drop surrounding punctuation."""
    normalized = _WS_RE.sub(' ', (text or '').casefold()).strip()
    return _EDGE_NOISE_RE.sub('', normalized)


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimate.

    CJK / Hangul / Kana characters count as one token each; remaining text is
    estimated at roughly four characters per token (a conservative English
    approximation). The function is only the default counter — callers that
    have a real tokenizer can inject their own.
    """
    if not text:
        return 0

    cjk_chars = 0
    for char in text:
        code = ord(char)
        if any(low <= code <= high for low, high in _CJK_RANGES):
            cjk_chars += 1

    other_chars = len(text) - cjk_chars
    if other_chars <= 0:
        return cjk_chars
    return cjk_chars + max(1, ceil(other_chars / 4))


def normalize_memory_type(memory_type: str | None) -> str:
    """Normalize a memory type to the two supported priority classes."""
    return 'user' if (memory_type or '').strip().lower() == 'user' else 'context'


def lexical_relevance(text: str, query: str) -> float:
    """Deterministic fallback relevance in ``[0, 1]`` for candidates without a
    retrieval score.

    A full (case-insensitive) query substring is the strongest signal; otherwise
    latin word overlap and CJK bigram overlap provide a stable ordering.
    """
    haystack = (text or '').strip().lower()
    needle = (query or '').strip().lower()
    if not needle or not haystack:
        return 0.0

    score = 0.0
    if needle in haystack:
        score += 0.75

    query_terms = set(_WORD_RE.findall(needle))
    text_terms = set(_WORD_RE.findall(haystack))
    if query_terms:
        score += 0.25 * (len(query_terms & text_terms) / len(query_terms))

    cjk_query = ''.join(char for char in needle if any(low <= ord(char) <= high for low, high in _CJK_RANGES))
    cjk_text = ''.join(char for char in haystack if any(low <= ord(char) <= high for low, high in _CJK_RANGES))
    if len(cjk_query) >= 2 and len(cjk_text) >= 2:
        query_bigrams = {cjk_query[i : i + 2] for i in range(len(cjk_query) - 1)}
        text_bigrams = {cjk_text[i : i + 2] for i in range(len(cjk_text) - 1)}
        if query_bigrams:
            score += 0.25 * (len(query_bigrams & text_bigrams) / len(query_bigrams))

    return min(1.0, round(score, 6))


def relevance_from_distance(distance: float | None, rank: int = 0, total: int = 1) -> float:
    """Map a vector-search distance (lower is closer) to a higher-is-better
    relevance score in ``[0, 1]``. When no distance is available, fall back to
    the retriever's rank order (top hit = 1.0).
    """
    if distance is None:
        denominator = max(1, total)
        return max(0.0, min(1.0, 1.0 - rank / denominator))
    try:
        value = float(distance)
    except (TypeError, ValueError):
        value = 1.0
    return max(0.0, min(1.0, 1.0 - value))


@dataclass
class MemoryCandidate:
    """One complete memory entry eligible for the model context."""

    content: str
    type: str = 'context'
    path: str | None = None
    id: str | None = None
    # Retrieval relevance; higher is better. ``None`` falls back to a lexical
    # score against the query during ranking.
    score: float | None = None
    # Where the candidate came from (user_list / path_neighborhood / vector ...).
    source: str = 'unknown'
    # Explicit render section override; defaults are derived from type/source.
    section: str | None = None
    updated_at: int = 0
    # Fixed token cost of the rendered entry line. When set, the counter is not
    # called — this is how tests pin exact budgets.
    tokens: int | None = None
    # Explicit display label (without the leading ``- ``); defaults to
    # ``path: content`` so path labels are always preserved.
    label: str | None = None

    def memory_type(self) -> str:
        return normalize_memory_type(self.type)

    def display_label(self) -> str:
        if self.label is not None:
            return self.label.strip()
        content = (self.content or '').strip()
        path = (self.path or '').strip() or None
        return f'{path}: {content}' if path else content

    def section_key(self) -> str:
        if self.section in SECTION_TITLES:
            return self.section
        if self.memory_type() == 'user':
            return SECTION_USER
        if self.source == 'path_neighborhood':
            return SECTION_NEIGHBORHOOD
        return SECTION_CONTEXT

    def rendered_line(self) -> str:
        return f'- {self.display_label()}'

    def token_cost(self, counter: TokenCounter) -> int:
        if self.tokens is not None:
            return max(0, int(self.tokens))
        return max(1, int(counter(self.rendered_line())))


@dataclass
class MemoryBudget:
    """Token budgets for one memory-context assembly.

    ``total_tokens`` bounds the whole memory block. ``user_tokens`` and
    ``context_tokens`` are controllable per-category quotas; ``None`` means no
    separate quota for that category (the total budget alone applies). Category
    quotas are effectively clamped to the total budget.
    """

    total_tokens: int = DEFAULT_TOTAL_TOKEN_BUDGET
    user_tokens: int | None = DEFAULT_USER_TOKEN_BUDGET
    context_tokens: int | None = DEFAULT_CONTEXT_TOKEN_BUDGET

    def quota_for(self, memory_type: str) -> int | None:
        quota = self.user_tokens if memory_type == 'user' else self.context_tokens
        if quota is None:
            return None
        return max(0, min(int(quota), max(0, int(self.total_tokens))))


@dataclass
class DropRecord:
    """An entry that was not sent to the model, with an observable reason."""

    id: str | None
    label: str
    reason: str
    tokens: int = 0
    detail: str = ''
    source: str = ''

    def as_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'label': self.label,
            'reason': self.reason,
            'tokens': self.tokens,
            'detail': self.detail,
            'source': self.source,
        }


@dataclass
class SelectionReport:
    """Outcome of :func:`select_memory_entries` — both the winner list and the
    auditable record of every rejected entry."""

    candidates_in: int
    selected: list[MemoryCandidate]
    dropped: list[DropRecord]
    used_tokens: int = 0
    budget: MemoryBudget | None = None
    quota_used: dict[str, int] = field(default_factory=lambda: {'user': 0, 'context': 0})
    duplicates: int = 0

    @property
    def selected_ids(self) -> list[str | None]:
        return [candidate.id for candidate in self.selected]

    def reason_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for drop in self.dropped:
            counts[drop.reason] = counts.get(drop.reason, 0) + 1
        return counts

    def drop_summary(self) -> str:
        counts = self.reason_counts()
        if not counts:
            return 'no drops'
        return ', '.join(f'{reason}={count}' for reason, count in sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            'candidates_in': self.candidates_in,
            'selected_count': len(self.selected),
            'selected_ids': self.selected_ids,
            'used_tokens': self.used_tokens,
            'budget_tokens': self.budget.total_tokens if self.budget else None,
            'quota_used': dict(self.quota_used),
            'duplicates': self.duplicates,
            'dropped': [drop.as_dict() for drop in self.dropped],
        }


@dataclass
class MemorySelection:
    """The selected entries, their rendered model-context text and report."""

    selected: list[MemoryCandidate]
    report: SelectionReport
    text: str

    @property
    def lines(self) -> list[str]:
        return [line for block in self.text.split('\n\n') for line in block.splitlines() if line.startswith('- ')]


def dedup_key(candidate: MemoryCandidate) -> tuple[str, str]:
    """Identity key for the same memory across retrieval sources."""
    if candidate.id:
        return ('id', str(candidate.id))
    return ('content', content_fingerprint(candidate.display_label()))


def rank_candidates(
    candidates: Iterable[MemoryCandidate],
    *,
    query: str | None = None,
) -> list[MemoryCandidate]:
    """Sort candidates by fixed type priority then retrieval relevance.

    The sort is fully deterministic: ``(type priority, -relevance, -updated_at,
    id-or-label)``. Candidates without an explicit score receive a lexical
    relevance against ``query`` (or ``0.0`` when no query is available).
    """

    def sort_key(candidate: MemoryCandidate) -> tuple:
        memory_type = candidate.memory_type()
        if candidate.score is not None:
            relevance = float(candidate.score)
        else:
            relevance = lexical_relevance(candidate.display_label(), query or '')
        return (
            TYPE_PRIORITY.get(memory_type, len(TYPE_PRIORITY)),
            -relevance,
            -(candidate.updated_at or 0),
            candidate.id or candidate.display_label(),
        )

    return sorted(candidates, key=sort_key)


def render_memory_blocks(
    selected: Sequence[MemoryCandidate],
    *,
    titles: dict[str, str] | None = None,
) -> str:
    """Render selected whole entries into the fixed ``[Section]`` blocks.

    Entries keep the ranking order within their section and every line is a
    complete ``- path: content`` entry — nothing is sliced.
    """
    section_titles = {**SECTION_TITLES, **(titles or {})}
    blocks: list[str] = []
    for section_key in (SECTION_USER, SECTION_NEIGHBORHOOD, SECTION_CONTEXT):
        lines = [candidate.rendered_line() for candidate in selected if candidate.section_key() == section_key]
        if lines:
            blocks.append(f'[{section_titles[section_key]}]\n' + '\n'.join(lines))
    return '\n\n'.join(blocks)


def select_memory_entries(
    candidates: Iterable[MemoryCandidate],
    *,
    budget: MemoryBudget | None = None,
    token_counter: TokenCounter | None = None,
    query: str | None = None,
    dedup: bool = True,
) -> MemorySelection:
    """Select complete memory entries that fit the budget.

    Algorithm:

    1. Rank all candidates by fixed type priority + retrieval relevance.
    2. Walk the ranked list; skip empty entries and merge duplicates (same id,
       else same normalized content fingerprint), recording each rejection.
    3. For each remaining entry compute its fixed token cost. Admit it only if
       the category quota and the total budget both still have room; otherwise
       discard the *whole* entry with ``category_quota_exceeded`` or
       ``token_budget_exceeded`` and continue with later entries.
    4. Render the admitted entries as complete labeled lines and return the
       auditable report alongside the text.

    No entry is ever truncated: the output contains only full rendered lines of
    admitted candidates.
    """
    budget = budget or MemoryBudget()
    counter = token_counter or estimate_tokens
    ranked = rank_candidates(candidates, query=query)

    report = SelectionReport(
        candidates_in=len(ranked),
        selected=[],
        dropped=[],
        budget=budget,
        quota_used={'user': 0, 'context': 0},
    )

    seen_keys: set[tuple[str, str]] = set()
    used_total = 0
    used_by_type: dict[str, int] = {'user': 0, 'context': 0}
    selected: list[MemoryCandidate] = []

    for candidate in ranked:
        label = candidate.display_label()
        if not label or not (candidate.content or '').strip():
            report.dropped.append(
                DropRecord(
                    id=candidate.id,
                    label=label or '(empty)',
                    reason=DROP_EMPTY,
                    tokens=0,
                    detail='memory content is empty',
                    source=candidate.source,
                )
            )
            continue

        cost = candidate.token_cost(counter)
        key = dedup_key(candidate)

        if dedup and key in seen_keys:
            report.duplicates += 1
            report.dropped.append(
                DropRecord(
                    id=candidate.id,
                    label=label,
                    reason=DROP_DUPLICATE,
                    tokens=cost,
                    detail=f'duplicate same memory ({key[0]}={key[1][:120]})',
                    source=candidate.source,
                )
            )
            continue
        if dedup:
            seen_keys.add(key)

        memory_type = candidate.memory_type()
        quota = budget.quota_for(memory_type)

        if quota is not None and used_by_type[memory_type] + cost > quota:
            report.dropped.append(
                DropRecord(
                    id=candidate.id,
                    label=label,
                    reason=DROP_QUOTA,
                    tokens=cost,
                    detail=(
                        f'{memory_type} quota={quota} tokens, used={used_by_type[memory_type]}, '
                        f'entry={cost}; whole entry discarded'
                    ),
                    source=candidate.source,
                )
            )
            continue

        if used_total + cost > budget.total_tokens:
            report.dropped.append(
                DropRecord(
                    id=candidate.id,
                    label=label,
                    reason=DROP_BUDGET,
                    tokens=cost,
                    detail=(
                        f'total budget={budget.total_tokens} tokens, used={used_total}, '
                        f'entry={cost}; whole entry discarded'
                    ),
                    source=candidate.source,
                )
            )
            continue

        selected.append(candidate)
        used_total += cost
        used_by_type[memory_type] += cost

    report.selected = selected
    report.used_tokens = used_total
    report.quota_used = dict(used_by_type)
    text = render_memory_blocks(selected)
    return MemorySelection(selected=selected, report=report, text=text)


def candidates_from_search_result(
    result: Any,
    *,
    source: str = 'vector',
    default_type: str = 'context',
) -> list[MemoryCandidate]:
    """Adapt a simulated (or real) vector-search result into candidates.

    Accepts the duck-typed ``SearchResult`` shape used by Open WebUI's vector
    clients (``ids``/``documents``/``metadatas``/``distances``, each a list with
    one query row). The path prefix stored in vector documents is stripped from
    the content, matching :func:`open_webui.utils.memory.recall_memories`.
    Distances are converted to higher-is-better relevance scores; when
    distances are absent the returned rank order is used.
    """
    ids_row = (getattr(result, 'ids', None) or [[]])[0]
    docs_row = (getattr(result, 'documents', None) or [[]])[0]
    metas_row = (getattr(result, 'metadatas', None) or [[]])[0]
    dists_row = (getattr(result, 'distances', None) or [[]])[0]

    total = max(1, len(docs_row or []))
    candidates: list[MemoryCandidate] = []
    for index, doc in enumerate(docs_row or []):
        if not doc:
            continue
        metadata = metas_row[index] if index < len(metas_row) and metas_row[index] else {}
        metadata = metadata or {}
        memory_id = ids_row[index] if index < len(ids_row) else None
        distance = dists_row[index] if index < len(dists_row) else None

        path = metadata.get('path')
        content = str(doc)
        if path and content.startswith(f'{path}\n'):
            content = content[len(path) + 1 :]

        candidates.append(
            MemoryCandidate(
                id=memory_id or None,
                content=content,
                type=metadata.get('type') or default_type,
                path=path or None,
                score=relevance_from_distance(distance, rank=index, total=total),
                source=source,
            )
        )
    return candidates
