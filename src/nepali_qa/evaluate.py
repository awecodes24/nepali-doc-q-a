"""
Measure how often retrieval finds the page that answers a question.

    python -m nepali_qa.evaluate                  # keyword baseline and embeddings
    python -m nepali_qa.evaluate --keyword-only   # needs no model or database
"""

import argparse
import json
import re
import sys
from math import comb
from pathlib import Path

from nepali_qa.keyword import BM25

TOP_K = 5


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def is_gold(chunk: dict, question: dict) -> bool:
    """True if the chunk comes from a page that answers the question."""
    return (
        chunk["filename"] == question["filename"]
        and chunk["page_number"] in question["pages"]
    )


def contains_answer(content: str, answer: str) -> bool:
    """Ignore spacing, and do not let ५० match inside १५०."""
    content = re.sub(r"[\s\u200c\u200d]", "", content)
    answer = re.sub(r"[\s\u200c\u200d]", "", answer)
    pattern = re.escape(answer)

    if answer[0].isdecimal():
        pattern = r"(?<!\d)" + pattern
    if answer[-1].isdecimal():
        pattern += r"(?!\d)"

    return re.search(pattern, content) is not None


def score(questions: list[dict], retrieve) -> tuple[dict, list[dict]]:
    """Run every question through retrieve(). Returns (metrics, misses)."""
    ranks, misses, answered = [], [], 0

    for question in questions:
        results = retrieve(question["question"])[:TOP_K]
        rank = next(
            (n for n, result in enumerate(results, 1) if is_gold(result, question)),
            None,
        )
        ranks.append(rank)
        answered += any(
            is_gold(result, question)
            and contains_answer(result["content"], question["answer"])
            for result in results
        )

        if rank is None:
            misses.append(question)

    total = len(questions)
    metrics = {
        f"hit@{k}": sum(rank is not None and rank <= k for rank in ranks) / total
        for k in (1, 3, TOP_K)
    }
    metrics[f"MRR@{TOP_K}"] = sum(1 / rank for rank in ranks if rank) / total
    metrics[f"answer@{TOP_K}"] = answered / total

    return metrics, misses


def chance_hit_rate(questions: list[dict], chunks: list[dict]) -> float:
    """The hit@5 expected from returning chunks at random."""
    total = len(chunks)
    k = min(TOP_K, total)
    rates = []

    for question in questions:
        wrong = sum(not is_gold(chunk, question) for chunk in chunks)
        rates.append(1 - comb(wrong, k) / comb(total, k))

    return sum(rates) / len(rates)


def check_questions(questions: list[dict], chunks: list[dict]) -> list[str]:
    """
    Ids of questions whose answer is in no chunk of the gold pages.

    Search cannot fix those: the text was extracted wrongly.
    """
    unreadable = []

    for question in questions:
        gold = [chunk for chunk in chunks if is_gold(chunk, question)]

        if not gold:
            raise SystemExit(
                f"{question['id']}: no chunk from {question['filename']} "
                f"pages {question['pages']}. Check the question file."
            )

        if not any(contains_answer(c["content"], question["answer"]) for c in gold):
            unreadable.append(question["id"])

    return unreadable


def report(questions: list[dict], chunks: list[dict], retrievers: dict) -> None:
    unreadable = check_questions(questions, chunks)
    results = {name: score(questions, fn) for name, fn in retrievers.items()}
    names = list(results)

    print(f"{len(questions)} questions, {len(chunks)} chunks\n")
    print(" " * 10 + "".join(f"{name.split('/')[-1]:>24}" for name in names))

    for metric in results[names[0]][0]:
        row = "".join(f"{results[name][0][metric]:>24.2f}" for name in names)
        print(f"{metric:<10}{row}")

    print(f"\nRandom results would score hit@{TOP_K} = "
          f"{chance_hit_rate(questions, chunks):.2f}")

    if unreadable:
        print("\nAnswer missing from the extracted text (an OCR problem, "
              f"not a search problem): {', '.join(unreadable)}")

    last = names[-1]

    if results[last][1]:
        print(f"\nRight page not in the top {TOP_K} ({last}):")

        for question in results[last][1]:
            print(f"  {question['id']}  {question['question']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval")
    parser.add_argument(
        "--questions", type=Path, default=Path("eval/questions.jsonl")
    )
    parser.add_argument("--keyword-only", action="store_true")
    parser.add_argument(
        "--chunks", type=Path, default=Path("data/processed/chunks.jsonl"),
        help="used only with --keyword-only",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    questions = read_jsonl(args.questions)

    if args.keyword_only:
        chunks = [c for c in read_jsonl(args.chunks) if c["eligible_for_embedding"]]
        report(questions, chunks, {"keyword": BM25(chunks).search})
        return

    # Imported here so --keyword-only stays quick and needs no database
    from nepali_qa import db
    from nepali_qa.embeddings import Embedder

    with db.connect() as connection:
        embedder = Embedder()

        def dense(question: str) -> list[dict]:
            vector = embedder.embed_query(question)
            return db.search(connection, vector, embedder.name, TOP_K)

        try:
            dense("परीक्षण")  # stop early if the index is missing or outdated
        except RuntimeError as error:
            raise SystemExit(str(error))

        # Both methods search exactly the same chunks
        chunks = connection.execute(
            "SELECT filename, page_number, content FROM chunks ORDER BY chunk_id"
        ).fetchall()

        report(questions, chunks, {
            "keyword": BM25(chunks).search,
            embedder.name: dense,
        })


if __name__ == "__main__":
    main()
