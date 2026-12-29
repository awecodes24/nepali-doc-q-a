"""
Embed the chunks from ingestion and store them in PostgreSQL.

Run from the project root, after ingestion:
    python -m nepali_qa.index
"""

import argparse
import json
from pathlib import Path

from nepali_qa import db
from nepali_qa.chunking import split_to_fit
from nepali_qa.embeddings import Embedder


def load_chunks(path: Path) -> list[dict]:
    """Read chunks.jsonl, keeping only chunks that passed the quality check."""
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    return [record for record in records if record["eligible_for_embedding"]]


def fit_to_model(records, embedder, max_tokens: int) -> tuple[list[dict], int]:
    """Split over-long chunks. Returns (chunks, how many needed splitting)."""
    fitted = []
    split_count = 0

    for record in records:
        pieces = split_to_fit(record["content"], embedder.count_tokens, max_tokens)
        split_count += len(pieces) > 1

        for number, piece in enumerate(pieces, start=1):
            suffix = f".{number}" if len(pieces) > 1 else ""
            fitted.append({
                **record,
                "chunk_id": record["chunk_id"] + suffix,
                "content": piece,
            })

    return fitted, split_count


def main():
    parser = argparse.ArgumentParser(description="Build the vector index")
    parser.add_argument(
        "--chunks", type=Path, default=Path("data/processed/chunks.jsonl")
    )
    parser.add_argument(
        "--max-tokens", type=int,
        help="chunk size limit; default is the model's own limit",
    )
    args = parser.parse_args()

    if not args.chunks.is_file():
        raise SystemExit(f"{args.chunks} not found. Run ingestion first.")

    records = load_chunks(args.chunks)

    if not records:
        raise SystemExit("No chunks are eligible for search.")

    # Fail on a stopped database before spending time on the model
    with db.connect() as connection:
        embedder = Embedder()
        max_tokens = min(args.max_tokens or embedder.max_tokens, embedder.max_tokens)
        chunks, split_count = fit_to_model(records, embedder, max_tokens)

        print(f"Model: {embedder.name} (limit {max_tokens} tokens)")
        print(f"Chunks: {len(records)} read, {split_count} too long and split, "
              f"{len(chunks)} to embed")

        vectors = embedder.embed_passages([chunk["content"] for chunk in chunks])
        db.replace_index(connection, chunks, vectors, embedder.name)

    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()
