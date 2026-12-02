import logging

from open_webui.retrieval.models.base_reranker import BaseReranker

log = logging.getLogger(__name__)

# Jina rerankers use an 8k-token context window (jina-reranker-v3 / v3.5).
# Reserve room for the query and special tokens; only the document portion is
# truncated so every candidate keeps its original identity and ordering.
DEFAULT_JINA_MAX_DOC_TOKENS = 8000


class JinaReranker(BaseReranker):
    """In-process Jina reranker (jinaai/jina-reranker-v3 / v3.5).

    The model is a SentenceTransformers ``CrossEncoder``. This wrapper adds:
      * deterministic truncation of over-long documents (token-based, head kept)
      * safe handling of empty candidate sets
      * failure isolation: load or scoring errors are logged and surface as
        ``None`` so callers fall back to their original ordering instead of
        breaking retrieval.

    Tests inject ``model_loader`` / ``tokenizer_loader`` fakes so no model
    weights are downloaded.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        max_doc_tokens: int = DEFAULT_JINA_MAX_DOC_TOKENS,
        trust_remote_code: bool = True,
        model_loader=None,
        tokenizer_loader=None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.max_doc_tokens = max_doc_tokens
        self.trust_remote_code = trust_remote_code
        self.model = None
        self.tokenizer = None

        # Allow callers (tests) to inject fakes; otherwise load the real runtime.
        if model_loader is not None:
            self.model = model_loader
        if tokenizer_loader is not None:
            self.tokenizer = tokenizer_loader

        if self.model is None:
            self.model = self._load_model()
        if self.tokenizer is None:
            self.tokenizer = self._load_tokenizer()

    def _load_model(self):
        import sentence_transformers
        import torch
        from open_webui.env import (
            DEVICE_TYPE,
            SENTENCE_TRANSFORMERS_CROSS_ENCODER_BACKEND,
            SENTENCE_TRANSFORMERS_CROSS_ENCODER_MODEL_KWARGS,
            SENTENCE_TRANSFORMERS_CROSS_ENCODER_SIGMOID_ACTIVATION_FUNCTION,
        )

        log.info('JinaReranker: loading model %s', self.model_name_or_path)
        activation_fn = torch.nn.Sigmoid() if SENTENCE_TRANSFORMERS_CROSS_ENCODER_SIGMOID_ACTIVATION_FUNCTION else None
        return sentence_transformers.CrossEncoder(
            self.model_name_or_path,
            device=self.device or DEVICE_TYPE,
            trust_remote_code=self.trust_remote_code,
            backend=SENTENCE_TRANSFORMERS_CROSS_ENCODER_BACKEND,
            model_kwargs=SENTENCE_TRANSFORMERS_CROSS_ENCODER_MODEL_KWARGS,
            activation_fn=activation_fn,
        )

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        log.info('JinaReranker: loading tokenizer %s', self.model_name_or_path)
        return AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )

    def _truncate_document(self, document: str) -> tuple[str, bool]:
        """Truncate a document to ``max_doc_tokens`` tokens, keeping the head.

        Returns the (possibly truncated) text and whether truncation happened.
        Decoding back to text keeps the downstream CrossEncoder input as plain
        strings; truncation never changes candidate count or ordering.
        """
        if not document:
            return document, False

        token_ids = self.tokenizer.encode(document, add_special_tokens=False)
        if len(token_ids) <= self.max_doc_tokens:
            return document, False

        truncated_ids = token_ids[: self.max_doc_tokens]
        truncated_text = self.tokenizer.decode(truncated_ids, skip_special_tokens=True)
        log.warning(
            'JinaReranker: document truncated from %s to %s tokens (model=%s)',
            len(token_ids),
            self.max_doc_tokens,
            self.model_name_or_path,
        )
        return truncated_text, True

    def predict(self, sentences: list[tuple[str, str]], batch_size: int = 32) -> list[float] | None:
        """Score ``(query, document)`` pairs in their given order.

        Returns one float score per input pair, aligned by index, or ``None``
        when scoring fails. An empty candidate list returns an empty list.
        """
        if not sentences:
            return []

        try:
            query = sentences[0][0]
            pairs: list[tuple[str, str]] = []
            truncated_any = False
            for _, document in sentences:
                truncated_text, was_truncated = self._truncate_document(document or '')
                truncated_any = truncated_any or was_truncated
                pairs.append((query, truncated_text))

            if truncated_any:
                log.debug('JinaReranker:predict:truncated pairs present, model=%s', self.model_name_or_path)

            raw_scores = self.model.predict(pairs, batch_size=int(batch_size))

            # CrossEncoder returns a numpy array; normalize to a plain list of
            # Python floats so JSON/downstream handling is deterministic.
            scores = [float(score) for score in raw_scores]

            if len(scores) != len(sentences):
                log.error(
                    'JinaReranker: score count mismatch: got %s scores for %s documents',
                    len(scores),
                    len(sentences),
                )
                return None
            return scores
        except Exception as e:
            log.error('JinaReranker:predict failed: %s: %s', type(e).__name__, e)
            return None
