"""Keyword search (BM25), the baseline the embedding model has to beat."""

import math
import re
from collections import Counter


def terms(text: str, size: int = 4) -> list[str]:
    """
    Character 4-grams of each word.

    Nepali attaches postpositions to words (परीक्षामा, परीक्षाको), so matching
    whole words only would miss many of them.
    """
    words = re.split(r"[\s।,.;:()?!\"'‘’“”/\-]+", text.lower())

    return [
        word[i:i + size]
        for word in words if word
        for i in range(max(len(word) - size + 1, 1))
    ]


class BM25:
    """Rank chunks by the query terms they share; rare terms count for more."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("No chunks to search")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.counts = [Counter(terms(chunk["content"])) for chunk in chunks]
        self.lengths = [sum(counts.values()) for counts in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)

        appears_in = Counter(term for counts in self.counts for term in counts)
        self.idf = {
            term: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5))
            for term, n in appears_in.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        wanted = set(terms(query))
        scored = []

        for chunk, counts, length in zip(self.chunks, self.counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            score = sum(
                self.idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + norm)
                for term in wanted if term in counts
            )

            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]
