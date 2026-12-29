import httpx
import pytest

from nepali_qa.answer import NOT_FOUND_MESSAGE, build_prompt, parse_reply
from nepali_qa.evaluate_answers import is_correct
from nepali_qa.llm import ChatModel, LLMError

CHUNK = {
    "filename": "a.pdf", "page_number": 3, "content": "शुल्क रु. ४,०००",
    "score": 0.9, "quality_status": "good",
}


def model(handler) -> ChatModel:
    """A ChatModel whose requests go to `handler` instead of the network."""
    return ChatModel(
        base_url="http://test/v1", api_key="key", retry_wait=0,
        transport=httpx.MockTransport(handler),
    )


def test_prompt_numbers_the_passages():
    prompt = build_prompt("शुल्क कति?", [CHUNK])

    assert "[1] a.pdf, page 3\nशुल्क रु. ४,०००" in prompt
    assert prompt.endswith("Question: शुल्क कति?")


def test_reply_marks_the_cited_sources():
    result = parse_reply("रु. ४,००० [१]", [CHUNK, CHUNK])

    assert result["found"]
    assert [source["cited"] for source in result["sources"]] == [True, False]


def test_refusal_has_no_sources():
    result = parse_reply("NOT_FOUND", [CHUNK])

    assert result == {"answer": NOT_FOUND_MESSAGE, "found": False, "sources": []}


def test_answer_check_treats_both_digit_sets_alike():
    item = {"answer": "८,६५,०३८"}

    assert is_correct({"found": True, "answer": "Rs 8,65,038.46 [1]"}, item)
    assert not is_correct({"found": True, "answer": "रु ५,५५,०३८ [1]"}, item)


def test_unanswerable_question_must_be_refused():
    assert is_correct({"found": False, "answer": NOT_FOUND_MESSAGE}, {})
    assert not is_correct({"found": True, "answer": "17"}, {})


def test_model_retries_after_a_rate_limit():
    responses = [
        httpx.Response(429),
        httpx.Response(200, json={"choices": [
            {"message": {"content": "<think>hmm</think> ठीक"}}
        ]}),
    ]

    assert model(lambda request: responses.pop(0)).complete("s", "u") == "ठीक"


def test_model_failure_raises_llm_error():
    failing = model(lambda request: httpx.Response(401, text="bad key"))

    with pytest.raises(LLMError, match="401"):
        failing.complete("s", "u")
