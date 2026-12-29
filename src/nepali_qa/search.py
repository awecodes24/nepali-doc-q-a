"""
Show the chunks retrieved for a question.

    python -m nepali_qa.search                 # ask several questions
    python -m nepali_qa.search "तपाईंको प्रश्न"    # ask one
"""

import argparse
import sys

from nepali_qa import db
from nepali_qa.embeddings import Embedder


def show(results: list[dict]) -> None:
    for rank, result in enumerate(results, start=1):
        flag = "" if result["quality_status"] == "good" else "  [check original]"
        print(f"\n{rank}. {result['score']:.3f}  {result['filename']} "
              f"page {result['page_number']}{flag}")
        print(f"   {' '.join(result['content'].split())[:300]}")


def main():
    parser = argparse.ArgumentParser(description="Search the index")
    parser.add_argument("question", nargs="?")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    args = parser.parse_args()

    # Windows would otherwise fail on Devanagari when output is redirected
    sys.stdout.reconfigure(encoding="utf-8")

    embedder = Embedder()

    with db.connect() as connection:
        def answer(question: str) -> None:
            vector = embedder.embed_query(question)

            try:
                show(db.search(connection, vector, embedder.name, args.top_k))
            except RuntimeError as error:
                raise SystemExit(str(error))

        if args.question:
            answer(args.question)
            return

        while question := input("\nप्रश्न (Enter to quit): ").strip():
            answer(question)


if __name__ == "__main__":
    main()
