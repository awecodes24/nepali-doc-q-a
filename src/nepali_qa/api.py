"""
HTTP API.

    uvicorn nepali_qa.api:app
"""

import logging
import math
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from nepali_qa import db
from nepali_qa.answer import QA
from nepali_qa.config import RATE_LIMIT_PER_MINUTE
from nepali_qa.embeddings import Embedder
from nepali_qa.llm import ChatModel, LLMError

logger = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "static" / "index.html"


class RateLimiter:
    """At most `limit` calls in any `window` seconds, counted across all users."""

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait_time(self) -> float:
        """Record a call and return 0, or return the seconds until one is free."""
        if self.limit <= 0:
            return 0

        with self.lock:
            now = self.clock()

            while self.calls and now - self.calls[0] >= self.window:
                self.calls.popleft()

            if len(self.calls) < self.limit:
                self.calls.append(now)
                return 0

            return self.window - (now - self.calls[0])


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model and open connections once, not on every request
    chat = ChatModel()  # fails at once if the key is missing
    pool = db.open_pool()
    app.state.pool = pool
    app.state.qa = QA(Embedder(), chat)
    app.state.limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)
    yield
    pool.close()


app = FastAPI(title="Nepali Document Q&A", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PAGE)


@app.get("/health")
def health(request: Request):
    try:
        with request.app.state.pool.connection() as connection:
            count = db.count_chunks(connection)
    except psycopg.Error:
        logger.exception("Database check failed")
        raise HTTPException(503, "The database or index is unavailable")

    return {"status": "ok", "chunks": count}


@app.post("/ask")
def ask(body: Question, request: Request):
    question = body.question.strip()

    if not question:
        raise HTTPException(422, "The question is empty")

    wait = request.app.state.limiter.wait_time()

    if wait:
        raise HTTPException(
            429,
            "Too many questions right now. Try again in a minute.",
            headers={"Retry-After": str(math.ceil(wait))},
        )

    qa = request.app.state.qa

    # Clients get a short message; the details go to the server log
    try:
        started = time.perf_counter()

        with request.app.state.pool.connection() as connection:
            chunks = qa.retrieve(connection, question)

        retrieved = time.perf_counter()

        # The connection is already released during the slow model call
        result = qa.generate(question, chunks)
        result["timing_ms"] = {
            "retrieval": round((retrieved - started) * 1000),
            "generation": round((time.perf_counter() - retrieved) * 1000),
        }
        return result
    except LLMError:
        logger.exception("Language model failed")
        raise HTTPException(502, "The language model is unavailable")
    except ValueError as error:  # too long for the embedding model
        raise HTTPException(422, str(error))
    except (RuntimeError, psycopg.Error):
        logger.exception("Search failed")
        raise HTTPException(503, "The search index is not available")