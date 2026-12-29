"""PostgreSQL + pgvector: store chunk vectors and search them."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from nepali_qa.config import DATABASE_URL


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    """Open a connection that understands the vector type."""
    connection = psycopg.connect(url, autocommit=True, row_factory=dict_row)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)
    return connection


def replace_index(connection, records: list[dict], vectors, model_name: str) -> None:
    """
    Rebuild the chunks table in one transaction.

    A failure part-way rolls back and leaves the previous index in place.
    """
    dimension = int(len(vectors[0]))

    with connection.transaction():
        connection.execute("DROP TABLE IF EXISTS chunks")
        connection.execute(f"""
            CREATE TABLE chunks (
                chunk_id        text    PRIMARY KEY,
                document_id     text    NOT NULL,
                filename        text    NOT NULL,
                page_number     integer NOT NULL,
                quality_status  text    NOT NULL,
                content         text    NOT NULL,
                model           text    NOT NULL,
                embedding       vector({dimension}) NOT NULL
            )
        """)

        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO chunks VALUES (
                    %(chunk_id)s, %(document_id)s, %(filename)s,
                    %(page_number)s, %(quality_status)s, %(content)s,
                    %(model)s, %(embedding)s
                )
                """,
                [
                    {**record, "model": model_name, "embedding": vector}
                    for record, vector in zip(records, vectors, strict=True)
                ],
            )

        # <=> is cosine distance, so the index uses the matching operator class
        connection.execute(
            "CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops)"
        )


def search(connection, query_vector, model_name: str, top_k: int = 5) -> list[dict]:
    """Return the top_k chunks closest to the query, best first."""
    try:
        indexed = connection.execute("SELECT model FROM chunks LIMIT 1").fetchone()
    except psycopg.errors.UndefinedTable:
        indexed = None

    if indexed is None:
        raise RuntimeError("No index yet. Run: python -m nepali_qa.index")

    # Vectors from two models are not comparable, even at the same size
    if indexed["model"] != model_name:
        raise RuntimeError(
            f"Index was built with {indexed['model']}, not {model_name}. "
            "Re-run indexing."
        )

    return connection.execute(
        """
        SELECT chunk_id, filename, page_number, quality_status, content,
               1 - (embedding <=> %(query)s) AS score
        FROM chunks
        ORDER BY embedding <=> %(query)s
        LIMIT %(top_k)s
        """,
        {"query": query_vector, "top_k": top_k},
    ).fetchall()


def count_chunks(connection) -> int:
    return connection.execute("SELECT count(*) AS total FROM chunks").fetchone()["total"]


def open_pool(url: str = DATABASE_URL) -> ConnectionPool:
    """Keep a few connections open, so a request does not pay to connect."""
    connect(url).close()  # fails fast, and creates the vector extension

    return ConnectionPool(
        url,
        min_size=1,
        max_size=5,
        timeout=10,  # seconds a request waits before giving up
        check=ConnectionPool.check_connection,  # replace dead connections
        kwargs={"autocommit": True, "row_factory": dict_row},
        configure=register_vector,
        open=True,
    )