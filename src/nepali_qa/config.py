"""Settings shared by indexing and search. Override with environment variables."""

import os

# Port 5433 avoids a clash with a PostgreSQL already installed on the machine.
# 127.0.0.1 (not "localhost") matches the address Docker publishes.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@127.0.0.1:5433/nepali_qa",
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
