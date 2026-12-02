"""Verification for budget-aware, whole-entry memory selection.

The task requires the new selection order to be checked with:

* **simulated retrieval results** (the duck-typed vector-search shape with
  ids/documents/metadatas/distances),
* **fixed token counts** (candidates carry explicit costs / an injected
  counter, so budget decisions are exact and tokenizer-independent),
* **two conflicting entries** (contradictory facts and competing
  type-vs-relevance signals) proving the ordering rule: fixed type priority
  first, retrieval relevance second, deterministic tie-breaks after that.

The selection engine itself is stdlib-only and is loaded directly from its file
so these tests run under any pytest interpreter. The last test exercises the
real ``open_webui.utils.memory.recall_memories`` wiring with monkeypatched
storage/retrieval/config and skips itself when the full backend dependency
chain is unavailable.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

import pytest

# The backend package needs the slim marker to avoid the optional chromadb
# import when only requirements-slim is installed; harmless in full installs.
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
os.environ.setdefault('WEBUI_SECRET_KEY', 'pytest-memory-secret-key')

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Load the pure selection module straight from disk (no open_webui package
# import side effects needed for the unit tests).
_ENGINE_PATH = BACKEND_DIR / 'open_webui' / 'utils' / 'memory_selection.py'
_spec = importlib.util.spec_from_file_location('memory_selection_under_test', _ENGINE_PATH)
ms = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ms
assert _spec.loader is not None
_spec.loader.exec_module(ms)

MemoryCandidate = ms.MemoryCandidate
MemoryBudget = ms.MemoryBudget
DropRecord = ms.DropRecord
select_memory_entries = ms.select_memory_entries
rank_candidates = ms.rank_candidates
candidates_from_search_result = ms.candidates_from_search_result
estimate_tokens = ms.estimate_tokens
DROP_BUDGET = ms.DROP_BUDGET
DROP_QUOTA = ms.DROP_QUOTA
DROP_DUPLICATE = ms.DROP_DUPLICATE
DROP_EMPTY = ms.DROP_EMPTY


# ── Test doubles ─────────────────────────────────────────────────────────────


class FakeSearchResult:
    """Minimal stand-in for the vector client ``SearchResult`` rows."""

    def __init__(self, ids, documents, metadatas, distances):
        self.ids = [list(ids)]
        self.documents = [list(documents)]
        self.metadatas = [list(metadatas)]
        self.distances = [list(distances)]


def make_candidate(
    candidate_id: str | None,
    content: str,
    *,
    memory_type: str = 'context',
    path: str | None = None,
    score: float | None = None,
    tokens: int | None = None,
    source: str = 'vector',
    section: str | None = None,
    updated_at: int = 0,
    label: str | None = None,
) -> MemoryCandidate:
    return MemoryCandidate(
        id=candidate_id,
        content=content,
        type=memory_type,
        path=path,
        score=score,
        tokens=tokens,
        source=source,
        section=section,
        updated_at=updated_at,
        label=label,
    )


def fixed_counter(cost_per_line: int):
    """A token counter that assigns every rendered line the same fixed cost."""
    return lambda _text: cost_per_line


class _ListLogHandler(logging.Handler):
    """Collect formatted records from the memory logger regardless of the
    application's own logging configuration/handlers."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def memory_log_messages():
    logger = logging.getLogger('open_webui.utils.memory')
    handler = _ListLogHandler()
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


# ── 1. Simulated retrieval results + ordering ────────────────────────────────


def test_simulated_retrieval_adapter_preserves_path_labels_and_scores():
    result = FakeSearchResult(
        ids=['mem-backup', 'mem-deploy', 'mem-pref'],
        documents=[
            'ops/database\nDatabase backups run every night at 02:00 UTC.',
            'ops/deploy\nProduction deploys happen on Tuesdays.',
            'User preferences\nThe user prefers concise answers.',
        ],
        metadatas=[
            {'path': 'ops/database', 'type': 'context'},
            {'path': 'ops/deploy', 'type': 'context'},
            {'path': 'User preferences', 'type': 'user'},
        ],
        distances=[0.12, 0.45, 0.30],
    )

    candidates = candidates_from_search_result(result)

    assert [c.id for c in candidates] == ['mem-backup', 'mem-deploy', 'mem-pref']
    # Distance (lower better) -> relevance (higher better), clamped to [0, 1].
    assert candidates[0].score == pytest.approx(0.88)
    assert candidates[1].score == pytest.approx(0.55)
    assert candidates[2].score == pytest.approx(0.70)
    # The path prefix is stripped from the document body but kept as a label.
    assert candidates[0].content == 'Database backups run every night at 02:00 UTC.'
    assert candidates[0].path == 'ops/database'
    assert candidates[0].rendered_line() == '- ops/database: Database backups run every night at 02:00 UTC.'
    assert candidates[2].memory_type() == 'user'


def test_order_is_fixed_type_priority_then_retrieval_relevance():
    """A low-score explicit user memory outranks every high-score context hit."""
    retrieved = candidates_from_search_result(
        FakeSearchResult(
            ids=['ctx-top', 'ctx-low', 'user-vector'],
            documents=['Top relevant context fact.', 'Weak context fact.', 'User fact from vector.'],
            metadatas=[
                {'path': 'ops/a', 'type': 'context'},
                {'path': 'ops/b', 'type': 'context'},
                {'path': None, 'type': 'user'},
            ],
            distances=[0.05, 0.80, 0.20],
        )
    )
    explicit_user = make_candidate(
        'user-explicit',
        'The user explicitly asked for weekly reports.',
        memory_type='user',
        source='user_list',
        score=0.10,
        tokens=10,
    )

    ranked = rank_candidates([*retrieved, explicit_user], query='weekly report context')

    # user-vector (score 0.80) before user-explicit (0.10): relevance inside the
    # fixed user priority class; both users before the context class regardless
    # of the context scores (0.95 and 0.20).
    assert [c.id for c in ranked] == ['user-vector', 'user-explicit', 'ctx-top', 'ctx-low']


def test_order_deterministic_tiebreak_by_recency_then_id():
    older = make_candidate(
        'tie-old', 'Same conflicting preference, old value.', memory_type='user', score=0.9, updated_at=1000
    )
    newer = make_candidate(
        'tie-new', 'Same conflicting preference, new value.', memory_type='user', score=0.9, updated_at=2000
    )
    ranked = rank_candidates([older, newer])
    assert [c.id for c in ranked] == ['tie-new', 'tie-old']


# ── 2. Fixed token counts and whole-entry budget selection ────────────────────


def test_fixed_token_counts_select_whole_entries_and_record_budget_drop():
    user_entry = make_candidate('u1', 'Explicit user fact.', memory_type='user', path='profile', score=0.9, tokens=12)
    context_high = make_candidate('c1', 'Highly relevant context fact.', path='ops/x', score=0.9, tokens=18)
    context_low = make_candidate('c2', 'Less relevant context fact.', path='ops/y', score=0.5, tokens=10)

    selection = select_memory_entries(
        [context_low, user_entry, context_high],  # input order must not matter
        budget=MemoryBudget(total_tokens=30, user_tokens=20, context_tokens=None),
        token_counter=fixed_counter(999),  # explicit tokens win; counter must be unused
    )

    # Ranking: u1 (type user) -> c1 (score .9) -> c2 (score .5).
    assert [c.id for c in selection.selected] == ['u1', 'c1']
    assert selection.report.used_tokens == 30
    assert selection.report.quota_used == {'user': 12, 'context': 18}

    assert len(selection.report.dropped) == 1
    dropped = selection.report.dropped[0]
    assert isinstance(dropped, DropRecord)
    assert dropped.id == 'c2'
    assert dropped.reason == DROP_BUDGET
    assert dropped.tokens == 10
    assert 'whole entry discarded' in dropped.detail

    # Every rendered line is a complete entry; the dropped fact never appears.
    assert selection.lines == [
        '- profile: Explicit user fact.',
        '- ops/x: Highly relevant context fact.',
    ]
    assert 'Less relevant context fact' not in selection.text
    assert selection.report.reason_counts() == {DROP_BUDGET: 1}


def test_budget_that_fits_all_entries_selects_all():
    entries = [make_candidate(f'e{i}', f'Fact number {i}.', score=0.5 + i * 0.1, tokens=10) for i in range(4)]
    selection = select_memory_entries(
        entries, budget=MemoryBudget(total_tokens=40, user_tokens=None, context_tokens=None)
    )
    assert len(selection.selected) == 4
    assert selection.report.dropped == []
    assert selection.report.used_tokens == 40


def test_single_entry_larger_than_budget_is_whole_dropped():
    huge = make_candidate('huge', 'A very long complete memory that cannot fit.', tokens=100)
    selection = select_memory_entries(
        [huge], budget=MemoryBudget(total_tokens=50, user_tokens=None, context_tokens=None)
    )
    assert selection.selected == []
    assert selection.text == ''
    assert selection.report.dropped[0].reason == DROP_BUDGET
    assert selection.report.to_dict()['dropped'][0]['id'] == 'huge'


def test_category_quotas_are_controllable_and_record_quota_drops():
    u1 = make_candidate('u1', 'User fact one.', memory_type='user', score=0.9, tokens=6, source='user_list')
    u2 = make_candidate('u2', 'User fact two.', memory_type='user', score=0.5, tokens=6, source='user_list')
    c1 = make_candidate('c1', 'Context fact.', score=0.8, tokens=5)

    selection = select_memory_entries(
        [u2, u1, c1],
        budget=MemoryBudget(total_tokens=100, user_tokens=10, context_tokens=100),
    )

    assert [c.id for c in selection.selected] == ['u1', 'c1']
    quota_drops = [d for d in selection.report.dropped if d.reason == DROP_QUOTA]
    assert [d.id for d in quota_drops] == ['u2']
    assert 'user quota=10' in quota_drops[0].detail
    assert selection.report.quota_used == {'user': 6, 'context': 5}


def test_zero_budget_drops_everything_with_reasons():
    entries = [make_candidate('a', 'Fact A.', tokens=5), make_candidate('b', 'Fact B.', tokens=5)]
    selection = select_memory_entries(
        entries,
        budget=MemoryBudget(total_tokens=0, user_tokens=0, context_tokens=0),
    )
    assert selection.selected == []
    assert {d.reason for d in selection.report.dropped} == {DROP_QUOTA, DROP_QUOTA}


# ── 3. Two conflicting entries verify selection order ─────────────────────────


def test_two_conflicting_entries_same_type_higher_relevance_wins_budget_slot():
    # Contradictory facts about the same preference. Equal token costs and a
    # budget for exactly one entry force the priority/relevance decision.
    coffee = make_candidate(
        'mem-coffee',
        'The user prefers coffee in the morning and finds tea too weak.',
        memory_type='user',
        path='preferences/drinks',
        score=0.95,
        tokens=20,
        updated_at=1000,
        source='user_list',
    )
    tea = make_candidate(
        'mem-tea',
        'The user prefers tea in the morning and avoids coffee.',
        memory_type='user',
        path='preferences/drinks',
        score=0.40,
        tokens=20,
        updated_at=3000,  # newer, but relevance is the primary in-class key
        source='user_list',
    )

    selection = select_memory_entries(
        [tea, coffee],
        budget=MemoryBudget(total_tokens=25, user_tokens=None, context_tokens=None),
        query='morning drink preference coffee tea',
    )

    assert [c.id for c in selection.selected] == ['mem-coffee']
    assert 'prefers coffee in the morning' in selection.text
    assert 'prefers tea in the morning' not in selection.text
    loser = selection.report.dropped[0]
    assert loser.id == 'mem-tea'
    assert loser.reason == DROP_BUDGET


def test_two_conflicting_entries_fixed_type_priority_beats_high_relevance_context():
    # The explicit user memory states the opposite of a high-score retrieved
    # context fact. Under a one-entry budget the fixed type priority decides.
    explicit_tea = make_candidate(
        'usr-tea',
        'The user explicitly stated: I prefer tea, never coffee.',
        memory_type='user',
        path='preferences/drinks',
        score=0.10,
        tokens=10,
        source='user_list',
    )
    retrieved_coffee = make_candidate(
        'ctx-coffee',
        'Observed context: the user usually orders coffee.',
        memory_type='context',
        path='preferences/drinks',
        score=0.99,
        tokens=10,
        source='vector',
    )

    selection = select_memory_entries(
        [retrieved_coffee, explicit_tea],
        budget=MemoryBudget(total_tokens=15, user_tokens=None, context_tokens=None),
    )

    assert [c.id for c in selection.selected] == ['usr-tea']
    assert selection.text.startswith('[User Memory]\n')
    assert 'I prefer tea, never coffee' in selection.text
    assert 'usually orders coffee' not in selection.text
    assert selection.report.dropped[0].id == 'ctx-coffee'
    assert selection.report.dropped[0].reason == DROP_BUDGET


def test_conflicting_pair_renders_in_fixed_section_order_when_budget_allows_both():
    explicit_tea = make_candidate(
        'usr-tea', 'The user explicitly prefers tea.', memory_type='user', path='drinks', score=0.2, tokens=10
    )
    retrieved_coffee = make_candidate(
        'ctx-coffee',
        'Retrieved context mentions coffee orders.',
        memory_type='context',
        path='drinks',
        score=0.99,
        tokens=10,
    )
    selection = select_memory_entries(
        [retrieved_coffee, explicit_tea],
        budget=MemoryBudget(total_tokens=100, user_tokens=50, context_tokens=50),
    )
    text = selection.text
    assert text.index('[User Memory]') < text.index('[Relevant Context]')
    assert text.index('prefers tea') < text.index('coffee orders')
    assert selection.report.dropped == []


# ── 4. Dedup and path labels ──────────────────────────────────────────────────


def test_same_memory_from_multiple_sources_is_deduplicated_and_label_kept():
    low_score_copy = make_candidate(
        'dup-1',
        'A durable fact reached via the user list.',
        path='team/rituals',
        score=0.30,
        tokens=5,
        source='user_list',
    )
    high_score_copy = make_candidate(
        'dup-1', 'A durable fact reached via the user list.', path='team/rituals', score=0.95, tokens=5, source='vector'
    )
    selection = select_memory_entries(
        [low_score_copy, high_score_copy],
        budget=MemoryBudget(total_tokens=100, user_tokens=None, context_tokens=None),
    )

    assert len(selection.selected) == 1
    # The highest-ranked representation wins the canonical copy.
    assert selection.selected[0].score == pytest.approx(0.95)
    assert selection.text.count('- team/rituals: A durable fact reached via the user list.') == 1
    assert selection.report.duplicates == 1
    assert [d.reason for d in selection.report.dropped] == [DROP_DUPLICATE]
    assert 'dup-1' in selection.report.dropped[0].detail


def test_idless_duplicates_merge_by_normalized_content_fingerprint():
    first = make_candidate(None, 'Same fact text.', path=None, score=0.5, tokens=4)
    second = make_candidate(None, 'same fact text', path=None, score=0.8, tokens=4)
    selection = select_memory_entries(
        [first, second], budget=MemoryBudget(total_tokens=100, user_tokens=None, context_tokens=None)
    )
    assert len(selection.selected) == 1
    assert selection.report.duplicates == 1


def test_path_label_is_preserved_for_every_section():
    user_entry = make_candidate(
        'u', 'Uses TypeScript for new services.', memory_type='user', path='stack/languages', tokens=4
    )
    neighborhood_entry = make_candidate(
        'n',
        'Weekly sync moves to 10:00.',
        memory_type='context',
        path='team/meetings',
        source='path_neighborhood',
        tokens=4,
    )
    context_entry = make_candidate(
        'c', 'Postgres is the primary datastore.', memory_type='context', path='ops/db', tokens=4
    )

    selection = select_memory_entries(
        [context_entry, neighborhood_entry, user_entry],
        budget=MemoryBudget(total_tokens=100, user_tokens=50, context_tokens=50),
    )

    assert (
        selection.text == '[User Memory]\n- stack/languages: Uses TypeScript for new services.\n\n'
        '[Memory Neighborhood]\n- team/meetings: Weekly sync moves to 10:00.\n\n'
        '[Relevant Context]\n- ops/db: Postgres is the primary datastore.'
    )


# ── 5. No truncated facts ever reach the rendered text ────────────────────────


@pytest.mark.parametrize('budget_tokens', [0, 3, 5, 7, 11, 20, 100])
def test_rendered_lines_are_always_whole_selected_entries(budget_tokens):
    entries = [
        make_candidate('a', 'Alpha memory with a complete fact.', path='p/a', tokens=5),
        make_candidate('b', 'Beta memory with another complete fact.', path='p/b', tokens=7),
        make_candidate('c', 'Gamma memory with a third complete fact.', path='p/c', tokens=11),
    ]
    selection = select_memory_entries(
        entries,
        budget=MemoryBudget(total_tokens=budget_tokens, user_tokens=None, context_tokens=None),
        token_counter=estimate_tokens,  # real deterministic counter; explicit tokens still pin costs
    )
    selected_lines = {c.rendered_line() for c in selection.selected}
    for line in selection.lines:
        assert line in selected_lines  # no sliced/half line
    # The block never ends with a fragment that is not a full entry line.
    if selection.text:
        assert selection.text.endswith(tuple(c.rendered_line() for c in selection.selected))


def test_empty_candidate_is_recorded_not_sent():
    empty = make_candidate('empty', '   ', tokens=0)
    good = make_candidate('good', 'A real fact.', tokens=3)
    selection = select_memory_entries(
        [empty, good], budget=MemoryBudget(total_tokens=50, user_tokens=None, context_tokens=None)
    )
    assert [c.id for c in selection.selected] == ['good']
    assert selection.report.dropped[0].reason == DROP_EMPTY


# ── 6. End-to-end wiring through the real recall_memories ────────────────────


def _load_memory_module_or_skip():
    try:
        import open_webui.utils.memory as memory_module  # noqa: F401
        import open_webui.utils.memory_selection as package_engine
    except Exception as exc:  # backend deps not installed in this interpreter
        pytest.skip(f'open_webui backend dependencies unavailable: {exc}')
    return memory_module, package_engine


def _fake_memory_rows():
    return [
        types.SimpleNamespace(
            id='mem-user-coffee',
            user_id='user-1',
            type='user',
            path='preferences/drinks',
            content='The user explicitly prefers coffee in the morning and dislikes tea.',
            meta=None,
            updated_at=2000,
            created_at=1000,
        ),
        types.SimpleNamespace(
            id='mem-user-chinese',
            user_id='user-1',
            type='user',
            path=None,
            content='The user prefers answers in Chinese.',
            meta=None,
            updated_at=1000,
            created_at=1000,
        ),
        types.SimpleNamespace(
            id='mem-ctx-backup',
            user_id='user-1',
            type='context',
            path='ops/database',
            content='Database backups run every night at 02:00 UTC.',
            meta=None,
            updated_at=1500,
            created_at=1000,
        ),
        types.SimpleNamespace(
            id='mem-ctx-deploy',
            user_id='user-1',
            type='context',
            path='ops/deploy',
            content='Production deploys happen on Tuesdays.',
            meta=None,
            updated_at=1200,
            created_at=1000,
        ),
        types.SimpleNamespace(
            id='mem-ctx-tea',
            user_id='user-1',
            type='context',
            path='preferences/drinks',
            content='The user prefers green tea over coffee.',
            meta=None,
            updated_at=1900,
            created_at=1000,
        ),
    ]


def _simulated_retrieval_result():
    return FakeSearchResult(
        ids=['mem-ctx-backup', 'mem-ctx-tea', 'mem-ctx-deploy'],
        documents=[
            'ops/database\nDatabase backups run every night at 02:00 UTC.',
            'preferences/drinks\nThe user prefers green tea over coffee.',
            'ops/deploy\nProduction deploys happen on Tuesdays.',
        ],
        metadatas=[
            {'path': 'ops/database', 'type': 'context'},
            {'path': 'preferences/drinks', 'type': 'context'},
            {'path': 'ops/deploy', 'type': 'context'},
        ],
        distances=[0.10, 0.20, 0.60],
    )


def test_recall_memories_uses_selection_order_budget_and_observable_drops(monkeypatch, memory_log_messages):
    memory_module, package_engine = _load_memory_module_or_skip()

    rows = _fake_memory_rows()

    async def fake_get_memories_by_user_id(user_id, db=None):
        assert user_id == 'user-1'
        return rows

    monkeypatch.setattr(memory_module.Memories, 'get_memories_by_user_id', fake_get_memories_by_user_id)

    # Simulated retrieval router, installed as a stub module so the real router
    # dependency chain (and its embedding/vector clients) is never imported.
    retrieval = _simulated_retrieval_result()

    class _QueryMemoryForm:
        def __init__(self, content=None, k=None):
            self.content = content
            self.k = k

    async def fake_query_memory(request, form_data, user):
        assert 'backup' in form_data.content
        assert form_data.k == 8
        return retrieval

    router_stub = types.ModuleType('open_webui.routers.memories')
    router_stub.QueryMemoryForm = _QueryMemoryForm
    router_stub.query_memory = fake_query_memory
    monkeypatch.setitem(sys.modules, 'open_webui.routers.memories', router_stub)

    async def fake_get_many(*keys, db=None):
        return {
            'memories.user_token_limit': 10,
            'memories.context_token_limit': 20,
            'memories.total_token_limit': 20,
        }

    monkeypatch.setattr(memory_module.Config, 'get_many', staticmethod(fake_get_many))
    # Fixed token count for every rendered line through the real wiring.
    monkeypatch.setattr(package_engine, 'estimate_tokens', lambda _text: 10)

    user = types.SimpleNamespace(id='user-1', role='user')
    messages = [
        {'role': 'user', 'content': 'What is our database backup schedule? Do I prefer coffee or tea in the morning?'}
    ]

    context = asyncio.run(memory_module.recall_memories(None, messages, user, model=None))

    assert context.startswith(memory_module.MEMORY_CONTEXT_OPEN + '\n')
    assert context.endswith('\n' + memory_module.MEMORY_CONTEXT_CLOSE)

    # The explicit user coffee memory (fixed type priority) and the exact-path
    # backup neighborhood entry fit the tight budget and are sent whole.
    assert '- preferences/drinks: The user explicitly prefers coffee in the morning and dislikes tea.' in context
    assert '- ops/database: Database backups run every night at 02:00 UTC.' in context

    # The conflicting high-relevance tea context loses the last budget slot and
    # must not be sent — and neither are the quota-overflowing user fact or the
    # low-relevance deploy context.
    assert 'green tea over coffee' not in context
    assert 'answers in Chinese' not in context
    assert 'Production deploys happen on Tuesdays' not in context

    # Drop reasons are observable in the application log with ids and reasons.
    log_text = '\n'.join(memory_log_messages)
    assert 'Memory context selection for user user-1' in log_text
    assert 'mem-ctx-tea' in log_text and DROP_BUDGET in log_text
    assert 'mem-user-chinese' in log_text and DROP_QUOTA in log_text

    # No truncated lines inside the tagged block.
    body = context.removeprefix(memory_module.MEMORY_CONTEXT_OPEN + '\n').removesuffix(
        '\n' + memory_module.MEMORY_CONTEXT_CLOSE
    )
    rendered_lines = [line for line in body.splitlines() if line.startswith('- ')]
    assert rendered_lines == [
        '- preferences/drinks: The user explicitly prefers coffee in the morning and dislikes tea.',
        '- ops/database: Database backups run every night at 02:00 UTC.',
    ]

    # The ``sent`` replay dedup still works through the new pipeline.
    sent_line = '- preferences/drinks: The user explicitly prefers coffee in the morning and dislikes tea.\n'
    context_again = asyncio.run(memory_module.recall_memories(None, messages, user, model=None, sent=sent_line))
    assert 'explicitly prefers coffee' not in context_again
    assert '- ops/database: Database backups run every night at 02:00 UTC.' in context_again


def test_recall_memories_returns_empty_when_model_disallows_memory(monkeypatch):
    memory_module, _ = _load_memory_module_or_skip()
    called = False

    async def boom(*args, **kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(memory_module.Memories, 'get_memories_by_user_id', boom)
    result = asyncio.run(
        memory_module.recall_memories(
            None,
            [{'role': 'user', 'content': 'hello'}],
            types.SimpleNamespace(id='u1', role='user'),
            model={'info': {'meta': {'capabilities': {'memory': False}}}},
        )
    )
    assert result == ''
    assert called is False
