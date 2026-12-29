"""
HTTP API.

    uvicorn nepali_qa.api:app
"""

import logging
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from nepali_qa import db
from nepali_qa.answer import QA
from nepali_qa.embeddings import Embedder
from nepali_qa.llm import ChatModel, LLMError

logger = logging.getLogger(__name__)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model and open connections once, not on every request
    chat = ChatModel()  # fails at once if the key is missing
    pool = db.open_pool()
    app.state.pool = pool
    app.state.qa = QA(Embedder(), chat)
    yield
    pool.close()


app = FastAPI(title="Nepali Document Q&A", lifespan=lifespan)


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

    qa = request.app.state.qa

    # Clients get a short message; the details go to the server log
    try:
        with request.app.state.pool.connection() as connection:
            chunks = qa.retrieve(connection, question)

        # The connection is already released during the slow model call
        return qa.generate(question, chunks)
    except LLMError:
        logger.exception("Language model failed")
        raise HTTPException(502, "The language model is unavailable")
    except ValueError as error:  # too long for the embedding model
        raise HTTPException(422, str(error))
    except (RuntimeError, psycopg.Error):
        logger.exception("Search failed")
        raise HTTPException(503, "The search index is not available")
