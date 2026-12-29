
"""Generate normalized text embeddings using Hugging Face models."""

from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from nepali_qa.config import EMBEDDING_MODEL


# Format: model name -> (query prefix, passage prefix)
PREFIXES = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "Ganu000/nepali-e5-base-v1": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
}


class Embedder:
    """Load one embedding model and reuse it for passages and queries."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        if model_name not in PREFIXES:
            raise ValueError(
                f"Unknown embedding model {model_name!r}. "
                "Add its query and passage prefixes to PREFIXES."
            )

        self.name = model_name
        self.query_prefix, self.passage_prefix = PREFIXES[model_name]

        # Automatically select an available device.
        self.model = SentenceTransformer(model_name)

        self.max_seq_length = self.model.max_seq_length

        if not self.max_seq_length or self.max_seq_length <= 0:
            raise RuntimeError(
                f"Model {model_name!r} did not expose a valid max_seq_length."
            )

        # Compatibility with index.py.
        self.max_tokens = self.max_seq_length

        # sentence-transformers >= 6 recommended API.
        self.embedding_dimension = self.model.get_embedding_dimension()

        if self.embedding_dimension is None:
            raise RuntimeError(
                f"Could not determine embedding dimension for {model_name!r}."
            )

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_text(text: str, label: str = "Text") -> None:
        if not isinstance(text, str):
            raise TypeError(f"{label} must be a string.")

        if not text.strip():
            raise ValueError(f"{label} cannot be empty.")

    # --------------------------------------------------
    # TOKEN COUNTING
    # --------------------------------------------------

    def _count_tokens(self, text: str, prefix: str) -> int:
        """Count prefix, content and tokenizer special tokens."""

        self._validate_text(text)

        encoded = self.model.tokenizer(
            prefix + text.strip(),
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )

        return len(encoded["input_ids"])

    def count_tokens(self, text: str) -> int:
        """Count tokens for a document passage."""
        return self._count_tokens(text, self.passage_prefix)

    def count_query_tokens(self, text: str) -> int:
        """Count tokens for a user query."""
        return self._count_tokens(text, self.query_prefix)

    # --------------------------------------------------
    # TOKEN LENGTH VALIDATION
    # --------------------------------------------------

    def _validate_lengths(
        self,
        texts: Sequence[str],
        prefix: str,
        label: str,
    ) -> None:
        """Reject inputs that exceed the model's sequence limit."""

        oversized = []

        for index, text in enumerate(texts, start=1):
            token_count = self._count_tokens(text, prefix)

            if token_count > self.max_tokens:
                oversized.append((index, token_count))

        if oversized:
            details = ", ".join(
                f"item {index}: {count} tokens"
                for index, count in oversized[:10]
            )

            extra = " ..." if len(oversized) > 10 else ""

            raise ValueError(
                f"{label} exceeds the model input limit of "
                f"{self.max_tokens} tokens ({details}{extra}). "
                "Split the text into smaller pieces before embedding."
            )

    # --------------------------------------------------
    # DOCUMENT EMBEDDINGS
    # --------------------------------------------------

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document passages into normalized (N, D) vectors."""

        if isinstance(texts, (str, bytes)):
            raise TypeError(
                "Passages must be a sequence of strings, not one string."
            )

        texts = list(texts)

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )

        # Prevent silent truncation.
        self._validate_lengths(
            texts,
            self.passage_prefix,
            "Document passage",
        )

        inputs = [
            self.passage_prefix + text.strip()
            for text in texts
        ]

        vectors = self.model.encode(
            inputs,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=len(inputs) > 16,
            convert_to_numpy=True,
        )

        return np.asarray(vectors, dtype=np.float32)

    # --------------------------------------------------
    # QUERY EMBEDDING
    # --------------------------------------------------

    def embed_query(self, text: str) -> np.ndarray:
        """Encode one user question into a normalized (D,) vector."""

        self._validate_text(text, "Query")

        # Prevent silent query truncation.
        self._validate_lengths(
            [text],
            self.query_prefix,
            "User query",
        )

        vector = self.model.encode(
            self.query_prefix + text.strip(),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        return np.asarray(vector, dtype=np.float32)
