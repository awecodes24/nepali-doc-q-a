from nepali_qa.chunking import split_to_fit


def count_words(text: str) -> int:
    return len(text.split())


def test_text_that_fits_is_unchanged():
    assert split_to_fit("एक दुई तीन", count_words, max_tokens=5) == ["एक दुई तीन"]


def test_long_text_is_split_without_losing_words():
    words = [f"w{i}" for i in range(100)]
    pieces = split_to_fit(" ".join(words), count_words, max_tokens=30, overlap_words=5)

    assert all(count_words(piece) <= 30 for piece in pieces)
    assert pieces[0].split()[-5:] == pieces[1].split()[:5]
    assert {word for piece in pieces for word in piece.split()} == set(words)


def test_overlap_bigger_than_a_piece_still_finishes():
    words = [f"w{i}" for i in range(20)]
    pieces = split_to_fit(" ".join(words), count_words, max_tokens=4, overlap_words=30)

    assert pieces[-1].split()[-1] == "w19"
    assert len(pieces) < 20
