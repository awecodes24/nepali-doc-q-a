"""API behaviour, with the model, embedder and database replaced by fakes."""

from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient

from nepali_qa import api, db
from nepali_qa.api import RateLimiter
from nepali_qa.llm import LLMError

CHUNK = {
    "filename": "a.pdf", "page_number": 3, "content": "शुल्क रु. ४,०००",
    "score": 0.9, "quality_status": "good",
}


class FakeEmbedder:
    name = "fake"

    def embed_query(self, text):
        return [0.0]


class FakeChat:
    reply = "रु. ४,००० [1]"

    def complete(self, system, user):
        if isinstance(self.reply, Exception):
            raise self.reply

        return self.reply


class FakePool:
    def connection(self):
        return nullcontext()

    def close(self):
        pass


@pytest.fixture
def chat():
    return FakeChat()


@pytest.fixture
def client(monkeypatch, chat):
    monkeypatch.setattr(api, "ChatModel", lambda: chat)
    monkeypatch.setattr(api, "Embedder", FakeEmbedder)
    monkeypatch.setattr(db, "open_pool", FakePool)
    monkeypatch.setattr(db, "search", lambda *args: [CHUNK])
    monkeypatch.setattr(db, "count_chunks", lambda connection: 1)

    with TestClient(api.app) as test_client:
        yield test_client


def ask(client, question="शुल्क कति?"):
    return client.post("/ask", json={"question": question})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "chunks": 1}


def test_ask_returns_the_answer_and_its_source(client):
    body = ask(client).json()

    assert body["answer"] == "रु. ४,००० [1]"
    assert body["sources"][0]["page"] == 3


def test_blank_question_is_rejected(client):
    assert ask(client, "   ").status_code == 422


def test_model_failure_is_a_502_without_details(client, chat):
    chat.reply = LLMError("secret upstream detail")
    response = ask(client)

    assert response.status_code == 502
    assert "secret" not in response.text


def test_missing_index_is_a_503(client, monkeypatch):
    def no_index(*args):
        raise RuntimeError("No index yet")

    monkeypatch.setattr(db, "search", no_index)

    assert ask(client).status_code == 503


def test_answer_reports_how_long_each_stage_took(client):
    assert set(ask(client).json()["timing_ms"]) == {"retrieval", "generation"}


def test_demo_page_is_served(client):
    page = client.get("/")

    assert page.status_code == 200
    assert "सूचना सोधपुछ" in page.text


def test_too_many_questions_get_a_429(client):
    client.app.state.limiter = RateLimiter(2)

    assert [ask(client).status_code for _ in range(2)] == [200, 200]

    refused = ask(client)
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) > 0


def test_rate_limit_frees_up_after_the_window():
    now = [0.0]
    limiter = RateLimiter(1, window=60, clock=lambda: now[0])

    assert limiter.wait_time() == 0
    assert limiter.wait_time() == 60

    now[0] = 60.0
    assert limiter.wait_time() == 0
