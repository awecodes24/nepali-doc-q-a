"""Database tests. They use their own database and a fake embedding model."""

import hashlib
import os

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from nepali_qa import db

TEST_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://postgres:postgres@127.0.0.1:5433/nepali_qa_test",
)


def fake_vector(text: str) -> np.ndarray:
    """Count character trigrams, so texts sharing words get similar vectors."""
    vector = np.zeros(256, dtype=np.float32)

    for i in range(len(text) - 2):
        digest = hashlib.md5(text[i:i + 3].encode()).hexdigest()
        vector[int(digest, 16) % 256] += 1

    return vector / np.linalg.norm(vector)


def record(chunk_id: str, content: str) -> dict:
    return {
        "chunk_id": chunk_id, "document_id": "doc", "filename": "a.pdf",
        "page_number": 1, "quality_status": "good", "content": content,
    }


def build(connection, *texts: str) -> None:
    records = [record(str(i), text) for i, text in enumerate(texts)]
    db.replace_index(connection, records, [fake_vector(t) for t in texts], "fake")


@pytest.fixture
def connection():
    name = conninfo_to_dict(TEST_URL)["dbname"]
    assert name.endswith("_test"), "tests drop tables: use a *_test database"

    try:
        with psycopg.connect(
            make_conninfo(TEST_URL, dbname="postgres"),
            autocommit=True, connect_timeout=3,
        ) as admin:
            found = admin.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
            ).fetchone()

            if not found:
                admin.execute(f'CREATE DATABASE "{name}"')
    except psycopg.OperationalError as error:
        pytest.skip(f"PostgreSQL is not reachable: {error}")

    with db.connect(TEST_URL) as test_connection:
        yield test_connection


def test_closest_chunk_ranks_first(connection):
    build(connection, "नेपाल राष्ट्र बैंक ऋणपत्र", "चिकित्सा शिक्षा प्रवेश परीक्षा")

    results = db.search(connection, fake_vector("प्रवेश परीक्षा"), "fake", top_k=2)

    assert [r["chunk_id"] for r in results] == ["1", "0"]
    assert results[0]["score"] > results[1]["score"]


def test_rebuild_replaces_old_rows(connection):
    build(connection, "पुरानो पाठ", "अर्को पुरानो पाठ")
    build(connection, "नयाँ पाठ")

    results = db.search(connection, fake_vector("पाठ"), "fake")

    assert [r["content"] for r in results] == ["नयाँ पाठ"]


def test_failed_rebuild_keeps_the_old_index(connection):
    build(connection, "पुरानो पाठ")
    duplicate = record("same", "नयाँ पाठ")

    with pytest.raises(psycopg.errors.UniqueViolation):
        db.replace_index(
            connection, [duplicate, duplicate],
            [fake_vector("नयाँ पाठ")] * 2, "fake",
        )

    results = db.search(connection, fake_vector("पाठ"), "fake")
    assert [r["content"] for r in results] == ["पुरानो पाठ"]


def test_searching_with_another_model_is_refused(connection):
    build(connection, "नेपाल राष्ट्र बैंक")

    with pytest.raises(RuntimeError, match="built with fake"):
        db.search(connection, fake_vector("बैंक"), "other-model")
