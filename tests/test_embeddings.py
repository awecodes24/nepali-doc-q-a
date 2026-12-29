
"""Unit tests for the Embedder contract; no model download required."""

import numpy as np
import pytest

from nepali_qa import embeddings as embeddings_module
from nepali_qa.embeddings import Embedder


class FakeTokenizer:
    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    ):
        count = len(text.split())

        if add_special_tokens:
            count += 2

        return {"input_ids": list(range(count))}


class FakeModel:
    max_seq_length = 8
    device = "cpu"
    tokenizer = FakeTokenizer()

    def get_embedding_dimension(self):
        return 4

    def encode(
        self,
        inputs,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ):
        if isinstance(inputs, str):
            inputs = [inputs]
            single = True
        else:
            single = False

        vectors = np.ones(
            (len(inputs), 4),
            dtype=np.float32,
        )

        if normalize_embeddings:
            vectors /= np.linalg.norm(
                vectors,
                axis=1,
                keepdims=True,
            )

        return vectors[0] if single else vectors


def make_embedder(monkeypatch):
    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        lambda model_name: FakeModel(),
    )

    return Embedder("intfloat/multilingual-e5-small")


def test_exposes_compatibility_attribute_for_index(monkeypatch):
    embedder = make_embedder(monkeypatch)

    assert embedder.max_tokens == embedder.max_seq_length == 8
    assert embedder.embedding_dimension == 4


def test_passage_token_count_includes_prefix_and_special_tokens(monkeypatch):
    embedder = make_embedder(monkeypatch)

    assert embedder.count_tokens("नेपाल राष्ट्र") == 5


def test_query_token_count_uses_query_prefix(monkeypatch):
    embedder = make_embedder(monkeypatch)

    assert embedder.count_query_tokens("नेपाल") == 4


def test_rejects_single_string_as_passage_collection(monkeypatch):
    embedder = make_embedder(monkeypatch)

    with pytest.raises(TypeError, match="sequence of strings"):
        embedder.embed_passages("नेपाल")


def test_empty_passage_list_returns_correct_empty_shape(monkeypatch):
    embedder = make_embedder(monkeypatch)

    vectors = embedder.embed_passages([])

    assert vectors.shape == (0, 4)


def test_rejects_oversized_passage(monkeypatch):
    embedder = make_embedder(monkeypatch)

    with pytest.raises(ValueError, match="input limit"):
        embedder.embed_passages(
            ["एक दुई तीन चार पाँच छ"]
        )


def test_rejects_oversized_query(monkeypatch):
    embedder = make_embedder(monkeypatch)

    with pytest.raises(ValueError, match="input limit"):
        embedder.embed_query(
            "एक दुई तीन चार पाँच छ"
        )


def test_embedding_methods_return_expected_shapes(monkeypatch):
    embedder = make_embedder(monkeypatch)

    passages = embedder.embed_passages(
        ["नेपाल", "राष्ट्र बैंक"]
    )

    query = embedder.embed_query("बैंक")

    assert passages.shape == (2, 4)
    assert query.shape == (4,)

    assert np.allclose(
        np.linalg.norm(passages, axis=1),
        1.0,
    )

    assert np.isclose(
        np.linalg.norm(query),
        1.0,
    )
