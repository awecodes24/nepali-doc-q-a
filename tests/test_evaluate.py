from pathlib import Path

from nepali_qa.evaluate import (
    chance_hit_rate,
    check_questions,
    contains_answer,
    read_jsonl,
    score,
)
from nepali_qa.keyword import BM25


def chunk(page: int, content: str) -> dict:
    return {"filename": "a.pdf", "page_number": page, "content": content}


def question(page: int, answer: str) -> dict:
    return {"id": "q1", "filename": "a.pdf", "pages": [page],
            "answer": answer, "question": "प्रश्न"}


def test_answer_match_ignores_spacing_but_respects_digits():
    assert contains_answer("न्यूनतम ५०  औं पर्सेन्टाइल", "५० औं")
    assert not contains_answer("न्यूनतम १५० औं पर्सेन्टाइल", "५० औं")


def test_score_uses_the_rank_of_the_first_gold_page():
    results = [chunk(1, "अर्को"), chunk(2, "पूर्णाङ्क २००")]
    metrics, misses = score([question(2, "२००")], lambda _: results)

    assert metrics["hit@1"] == 0 and metrics["hit@3"] == 1
    assert metrics["MRR@5"] == 0.5 and metrics["answer@5"] == 1
    assert misses == []


def test_chance_hit_rate():
    chunks = [chunk(page, "x") for page in range(10)]

    assert chance_hit_rate([question(0, "x")], chunks) == 0.5


def test_misread_answer_is_reported():
    chunks = [chunk(1, "रु 5,५५,०३८")]

    assert check_questions([question(1, "८,६५,०३८")], chunks) == ["q1"]


def test_keyword_search_matches_a_word_with_a_postposition():
    chunks = [chunk(1, "ऋणपत्र निष्कासन मिति"), chunk(2, "प्रवेश परीक्षामा सहभागी")]

    assert BM25(chunks).search("परीक्षा")[0]["page_number"] == 2


def test_question_file_is_well_formed():
    path = Path(__file__).parents[1] / "eval" / "questions.jsonl"
    questions = read_jsonl(path)

    assert len({q["id"] for q in questions}) == len(questions)

    for q in questions:
        assert q["question"].strip() and q["answer"].strip()
        assert q["pages"] and all(isinstance(page, int) for page in q["pages"])
