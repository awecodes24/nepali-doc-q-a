"""
Measure /ask latency against a running API.

    python eval/latency.py http://127.0.0.1:8000
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import httpx


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def main():
    parser = argparse.ArgumentParser(description="Measure answer latency")
    parser.add_argument("url")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument(
        "--pause", type=float, default=6.5,
        help="seconds between requests, to stay under the API's rate limit",
    )
    args = parser.parse_args()

    lines = Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line)["question"] for line in lines if line.strip()]
    times = {"total": [], "retrieval": [], "generation": []}
    failed = 0

    with httpx.Client(base_url=args.url, timeout=120) as client:
        # Not counted: a server that was asleep is slow once
        client.post("/ask", json={"question": questions[0]})

        for number in range(args.requests):
            time.sleep(args.pause)
            started = time.perf_counter()
            response = client.post(
                "/ask", json={"question": questions[number % len(questions)]}
            )
            elapsed = (time.perf_counter() - started) * 1000

            if response.status_code != 200:
                failed += 1
                print("x", end="", flush=True)
                continue

            times["total"].append(elapsed)

            for stage, value in response.json()["timing_ms"].items():
                times[stage].append(value)

            print(".", end="", flush=True)

    print(f"\n{len(times['total'])} answered, {failed} failed")

    for stage, values in times.items():
        if values:
            print(f"{stage:<11} p50 {statistics.median(values):6.0f} ms   "
                  f"p95 {percentile(values, 0.95):6.0f} ms")


if __name__ == "__main__":
    main()
