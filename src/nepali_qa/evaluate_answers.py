"""
Check the whole pipeline: are the final answers right?

    python -m nepali_qa.evaluate_answers

The automatic check looks for the expected words in each answer. It is strict,
so read eval/answers.jsonl for the ones it marks wrong.
"""

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

from nepali_qa import db
from nepali_qa.answer import QA
from nepali_qa.embeddings import Embedder
from nepali_qa.evaluate import contains_answer, read_jsonl
from nepali_qa.llm import ChatModel

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize(text: str) -> str:
    """Make 8,65,038 and ८,६५,०३८ compare equal, and drop citation numbers."""
    text = re.sub(r"\[[\d,\s]+\]", "", text).translate(DEVANAGARI_DIGITS)
    return re.sub(r"(?<=\d),(?=\d)", "", text).lower()


def is_correct(result: dict, item: dict) -> bool:
    """A question with no expected answer is right only if it is refused."""
    if "answer" not in item:
        return not result["found"]

    reply = normalize(result["answer"])
    expected = [item["answer"], *item.get("accept", [])]

    return result["found"] and any(
        contains_answer(reply, normalize(option)) for option in expected
    )


def report(rows: list[dict], total: int, output: Path) -> None:
    answerable = [row for row in rows if row["expected"] is not None]
    unanswerable = [row for row in rows if row["expected"] is None]
    times = sorted(row["seconds"] for row in rows)
    p95 = times[math.ceil(0.95 * len(times)) - 1]

    print(f"\n\nRan {len(rows)} of {total} questions")
    print(f"Answerable:   {sum(r['correct'] for r in answerable)}/{len(answerable)} correct")
    print(f"Unanswerable: {sum(r['correct'] for r in unanswerable)}/{len(unanswerable)} refused")
    print(f"Time per answer: median {statistics.median(times):.1f} s, p95 {p95:.1f} s")

    wrong = [row["id"] for row in rows if not row["correct"]]

    if wrong:
        print(f"Marked wrong (check {output}): {', '.join(wrong)}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate full answers")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument(
        "--unanswerable", type=Path, default=Path("eval/unanswerable.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("eval/answers.jsonl"))
    parser.add_argument(
        "--pause", type=float, default=4.5,
        help="seconds between questions, to stay within free rate limits",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    items = read_jsonl(args.questions) + read_jsonl(args.unanswerable)
    rows = []

    try:
        chat = ChatModel()
        qa = QA(Embedder(), chat)

        with db.connect() as connection:
            for item in items:
                started = time.perf_counter()
                chunks = qa.retrieve(connection, item["question"])
                result = qa.generate(item["question"], chunks)
                rows.append({
                    "id": item["id"],
                    "question": item["question"],
                    "expected": item.get("answer"),
                    "reply": result["answer"],
                    "correct": is_correct(result, item),
                    "seconds": round(time.perf_counter() - started, 2),
                })
                print(".", end="", flush=True)
                time.sleep(args.pause)
    except RuntimeError as error:  # keep the results gathered so far
        print(f"\nStopped: {error}")

    if not rows:
        raise SystemExit(1)

    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    report(rows, len(items), args.output)


if __name__ == "__main__":
    main()
