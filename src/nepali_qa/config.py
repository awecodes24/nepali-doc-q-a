"""Settings for indexing, search and answering. Override with environment variables."""

import os

# Port 5433 avoids a clash with a PostgreSQL already installed on the machine.
# 127.0.0.1 (not "localhost") matches the address Docker publishes.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@127.0.0.1:5433/nepali_qa",
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")

# Any OpenAI-compatible chat API works. The default is Gemini's free tier.
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai",
)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# Questions per minute across all users; protects the free model quota. 0 = off.
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))