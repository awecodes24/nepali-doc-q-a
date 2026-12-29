
"""Verify that index.py's fit_to_model contract matches Embedder."""

import importlib
import sys
import types


def test_index_fit_to_model_uses_embedder_token_contract(monkeypatch):

    # Avoid importing a real database connection.
    monkeypatch.setitem(
        sys.modules,
        "nepali_qa.db",
        types.ModuleType("nepali_qa.db"),
    )

    index_module = importlib.import_module("nepali_qa.index")

    class FakeEmbedder:
        max_tokens = 10

        @staticmethod
        def count_tokens(text):
            # Simulate passage prefix and two special tokens.
            return len(text.split()) + 3

    records = [{
        "chunk_id": "doc:1:1",
        "content": "एक दुई तीन चार पाँच छ सात आठ नौ दश एघार बाह्र",
    }]

    fitted, split_count = index_module.fit_to_model(
        records,
        FakeEmbedder(),
        FakeEmbedder.max_tokens,
    )

    assert split_count == 1
    assert len(fitted) > 1

    assert all(
        FakeEmbedder.count_tokens(row["content"]) <= 10
        for row in fitted
    )

    assert fitted[0]["chunk_id"].startswith("doc:1:1.")
