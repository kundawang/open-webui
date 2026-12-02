"""Tests for the in-process Jina reranker integration.

These tests never download model weights: the SentenceTransformers /
transformers runtime is replaced by in-memory fakes. They cover the three
required behaviors:

  1. ordering — scores are aligned to the original candidate documents and
     produce the expected sort,
  2. truncation — over-long documents are cut to the token budget head-first
     without changing candidate count or identity,
  3. fallback — empty candidates return [] and model load / scoring failures
     degrade to None so callers keep their original ordering.

Run with:  pytest backend/tests/test_jina_reranker.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BACKEND_DIR / 'open_webui' / 'retrieval' / 'models'


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeTokenizer:
    """Deterministic whitespace tokenizer standing in for AutoTokenizer."""

    def encode(self, text: str, add_special_tokens: bool = True):
        # One token id per whitespace word; ids are unique per distinct word.
        return [self._token_id(word) for word in text.split()]

    def decode(self, token_ids, skip_special_tokens: bool = True):
        id_to_word = {self._token_id(word): word for word in self._vocab}
        return ' '.join(id_to_word[i] for i in token_ids)

    @staticmethod
    def _token_id(word: str) -> int:
        # Stable positive id without external hashing surprises.
        return abs(hash(word)) % 100_000 + 1

    @property
    def _vocab(self):
        return getattr(self, '_words', [])

    # Keep decode symmetric: tests only round-trip through the same instance,
    # and ids map back via a fixed registry.
    def remember(self, words):
        self._words = list(dict.fromkeys([*getattr(self, '_words', []), *words]))


class DeterministicFakeTokenizer(FakeTokenizer):
    """Tokenizer whose id<->word mapping is fully recorded per call."""

    def encode(self, text: str, add_special_tokens: bool = True):
        words = text.split()
        self.remember(words)
        return [self._token_id(word) for word in words]


class FakeCrossEncoder:
    """Stand-in for sentence_transformers.CrossEncoder.

    The score is derived only from token overlap between query and document,
    so rankings are deterministic and interpretable in tests. Records every
    pair it scored so tests can assert truncation inputs.
    """

    def __init__(self, fail_on_predict: bool = False):
        self.fail_on_predict = fail_on_predict
        self.scored_pairs: list[tuple[str, str]] = []
        self.batch_sizes: list[int] = []

    def predict(self, pairs, batch_size: int = 32):
        if self.fail_on_predict:
            raise RuntimeError('simulated inference failure')
        self.batch_sizes.append(batch_size)
        scores = []
        for query, document in pairs:
            self.scored_pairs.append((query, document))
            query_words = set(query.split())
            doc_words = document.split()
            overlap = sum(1 for word in doc_words if word in query_words)
            scores.append(overlap / max(len(doc_words), 1))
        return scores


class FailingModel:
    def predict(self, pairs, batch_size: int = 32):
        raise RuntimeError('simulated inference failure')


class MismatchedModel:
    """Returns fewer scores than inputs — a broken runtime contract."""

    def predict(self, pairs, batch_size: int = 32):
        return [0.5]


# --------------------------------------------------------------------------- #
# Module loading with stubs (no torch / sentence_transformers / open_webui env)
# --------------------------------------------------------------------------- #


@pytest.fixture
def jina_module(monkeypatch):
    # Stub the heavy package tree so jina.py imports without torch installed.
    fake_open_webui = types.ModuleType('open_webui')
    fake_retrieval = types.ModuleType('open_webui.retrieval')
    fake_models_pkg = types.ModuleType('open_webui.retrieval.models')
    fake_base = types.ModuleType('open_webui.retrieval.models.base_reranker')
    fake_env = types.ModuleType('open_webui.env')

    class BaseReranker:
        pass

    fake_base.BaseReranker = BaseReranker
    fake_env.DEVICE_TYPE = 'cpu'
    fake_env.SENTENCE_TRANSFORMERS_CROSS_ENCODER_BACKEND = 'torch'
    fake_env.SENTENCE_TRANSFORMERS_CROSS_ENCODER_MODEL_KWARGS = None
    fake_env.SENTENCE_TRANSFORMERS_CROSS_ENCODER_SIGMOID_ACTIVATION_FUNCTION = True

    monkeypatch.setitem(sys.modules, 'open_webui', fake_open_webui)
    monkeypatch.setitem(sys.modules, 'open_webui.retrieval', fake_retrieval)
    monkeypatch.setitem(sys.modules, 'open_webui.retrieval.models', fake_models_pkg)
    monkeypatch.setitem(sys.modules, 'open_webui.retrieval.models.base_reranker', fake_base)
    monkeypatch.setitem(sys.modules, 'open_webui.env', fake_env)

    spec = importlib.util.spec_from_file_location(
        'open_webui.retrieval.models.jina',
        MODELS_DIR / 'jina.py',
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules['open_webui.retrieval.models.jina'] = module
    spec.loader.exec_module(module)
    return module


def _make_reranker(jina_module, model=None, tokenizer=None, max_doc_tokens=8000):
    return jina_module.JinaReranker(
        model_name_or_path='fake-jina-reranker',
        max_doc_tokens=max_doc_tokens,
        model_loader=model if model is not None else FakeCrossEncoder(),
        tokenizer_loader=tokenizer if tokenizer is not None else DeterministicFakeTokenizer(),
    )


# --------------------------------------------------------------------------- #
# 1. Ordering: scores map back to the original candidate documents
# --------------------------------------------------------------------------- #


def test_predict_returns_one_score_per_document_in_order(jina_module):
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model)
    query = 'machine learning model'
    documents = [
        'unrelated cooking recipe',
        'a machine learning model for ranking',
        'another machine learning model learning approach',
    ]
    sentences = [(query, doc) for doc in documents]

    scores = reranker.predict(sentences, batch_size=2)

    assert isinstance(scores, list)
    assert len(scores) == len(documents)
    assert all(isinstance(score, float) for score in scores)
    # Every score aligns by index with the candidate it scored.
    assert model.scored_pairs == [(query, doc) for doc in documents]
    assert model.batch_sizes == [2]


def test_scores_produce_expected_reranking_order(jina_module):
    reranker = _make_reranker(jina_module)
    query = 'machine learning model'
    documents = [
        'recipe for pasta',  # 0 overlap
        'machine learning model evaluation',  # 3/5 = 0.6
        'machine model',  # 2/2 = 1.0
    ]
    sentences = [(query, doc) for doc in documents]

    scores = reranker.predict(sentences)
    ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)

    assert [doc for doc, _ in ranked] == [
        'machine model',
        'machine learning model evaluation',
        'recipe for pasta',
    ]
    # Scores stay attached to their original document after sorting.
    assert dict(zip(documents, scores))['machine model'] == pytest.approx(1.0)


def test_rerank_preserves_document_identity_and_metadata(jina_module):
    """The reranker only scores; callers re-pair scores with original docs."""
    reranker = _make_reranker(jina_module)
    query = 'alpha beta'
    documents = [f'document number {i} alpha' for i in range(5)]
    identities = [f'id-{i}' for i in range(5)]
    sentences = [(query, doc) for doc in documents]

    scores = reranker.predict(sentences)
    assert len(scores) == len(identities)

    # Simulate the RerankCompressor re-pairing: index alignment is the contract.
    paired = list(zip(identities, documents, scores))
    reranked = sorted(paired, key=lambda item: item[2], reverse=True)
    assert [identity for identity, _, _ in reranked] == identities


# --------------------------------------------------------------------------- #
# 2. Truncation: over-long documents are cut head-first, count never changes
# --------------------------------------------------------------------------- #


def test_long_document_is_truncated_to_token_budget(jina_module):
    tokenizer = DeterministicFakeTokenizer()
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model, tokenizer=tokenizer, max_doc_tokens=10)

    long_document = ' '.join(f'word{i}' for i in range(50))
    scores = reranker.predict([('query', long_document)])

    assert len(scores) == 1
    scored_query, scored_document = model.scored_pairs[0]
    assert scored_query == 'query'
    assert len(scored_document.split()) == 10
    # Head is kept.
    assert scored_document.split()[0] == 'word0'
    # Original candidate text was not mutated.
    assert len(long_document.split()) == 50


def test_short_documents_pass_through_unmodified(jina_module):
    tokenizer = DeterministicFakeTokenizer()
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model, tokenizer=tokenizer, max_doc_tokens=100)

    document = 'short document text'
    reranker.predict([('query', document)])
    _, scored_document = model.scored_pairs[0]
    assert scored_document == document


def test_truncation_keeps_candidate_count_and_alignment(jina_module):
    reranker = _make_reranker(jina_module, max_doc_tokens=5)
    documents = [
        ' '.join(f'a{i}' for i in range(20)),  # long -> truncated
        'tiny doc',  # short -> untouched
        ' '.join(f'b{i}' for i in range(30)),  # long -> truncated
    ]
    sentences = [('query alpha', doc) for doc in documents]

    scores = reranker.predict(sentences)
    assert len(scores) == 3
    assert all(isinstance(score, float) for score in scores)


def test_truncation_uses_same_query_for_every_pair(jina_module):
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model, max_doc_tokens=3)
    query = 'shared query text'
    documents = [' '.join(f'w{i}' for i in range(10)) for _ in range(4)]

    reranker.predict([(query, doc) for doc in documents])
    assert all(pair[0] == query for pair in model.scored_pairs)
    assert len(model.scored_pairs) == 4


# --------------------------------------------------------------------------- #
# 3. Deterministic edge behavior: empty candidates, failures, load errors
# --------------------------------------------------------------------------- #


def test_empty_candidates_returns_empty_list(jina_module):
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model)

    assert reranker.predict([]) == []
    # The model must never be invoked for an empty candidate set.
    assert model.scored_pairs == []


def test_scoring_failure_returns_none_for_fallback(jina_module):
    reranker = _make_reranker(jina_module, model=FailingModel())
    result = reranker.predict([('query', 'document one'), ('query', 'document two')])
    assert result is None


def test_score_count_mismatch_returns_none(jina_module):
    reranker = _make_reranker(jina_module, model=MismatchedModel())
    result = reranker.predict([('query', 'a'), ('query', 'b')])
    assert result is None


def test_model_loader_failure_is_propagated_from_constructor(jina_module):
    def failing_loader():
        raise RuntimeError('weights not found')

    # When no injected fakes exist, the constructor calls the real loaders,
    # which are monkeypatched onto the module to fail deterministically.
    jina_module.JinaReranker._load_model = lambda self: failing_loader()  # type: ignore[method-assign]
    jina_module.JinaReranker._load_tokenizer = lambda self: DeterministicFakeTokenizer()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match='weights not found'):
        jina_module.JinaReranker(model_name_or_path='missing-model')


def test_tokenizer_failure_during_predict_returns_none(jina_module):
    class ExplodingTokenizer(DeterministicFakeTokenizer):
        def encode(self, text, add_special_tokens=True):
            raise RuntimeError('tokenizer crashed')

    reranker = _make_reranker(jina_module, tokenizer=ExplodingTokenizer())
    assert reranker.predict([('query', 'document')]) is None


def test_empty_document_is_scored_not_dropped(jina_module):
    """An empty string is still a candidate; it must keep its index slot."""
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model)
    documents = ['real content here', '', 'more content']

    scores = reranker.predict([('query', doc) for doc in documents])
    assert len(scores) == 3
    assert [pair[1] for pair in model.scored_pairs] == documents


def test_none_document_is_handled_deterministically(jina_module):
    model = FakeCrossEncoder()
    reranker = _make_reranker(jina_module, model=model)
    scores = reranker.predict([('query', None), ('query', 'valid doc')])  # type: ignore[list-item]
    assert len(scores) == 2
    assert model.scored_pairs[0][1] == ''


def test_default_token_limit_constant(jina_module):
    assert jina_module.DEFAULT_JINA_MAX_DOC_TOKENS == 8000
