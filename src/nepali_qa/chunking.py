"""Make sure no chunk is longer than the embedding model can read."""

from collections.abc import Callable


def split_to_fit(
    text: str,
    count_tokens: Callable[[str], int],
    max_tokens: int,
    overlap_words: int = 30,
) -> list[str]:
    """
    Split text on word boundaries into pieces of at most max_tokens.

    Text that already fits is returned unchanged. A model silently drops
    everything past its limit, so this text would never be searchable.
    """
    if count_tokens(text) <= max_tokens:
        return [text]

    words = text.split()
    pieces = []
    start = 0

    while True:
        # Binary search for the longest piece starting here that still fits
        low, high = start + 1, len(words)

        while low < high:
            middle = (low + high + 1) // 2

            if count_tokens(" ".join(words[start:middle])) <= max_tokens:
                low = middle
            else:
                high = middle - 1

        pieces.append(" ".join(words[start:low]))

        if low == len(words):
            return pieces

        # Overlap, but never more than half a piece, so we keep moving
        start = max(low - min(overlap_words, (low - start) // 2), start + 1)
