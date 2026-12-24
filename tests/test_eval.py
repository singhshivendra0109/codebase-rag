"""Tests for eval.py metrics and retry behavior (no API or model calls)."""

import pytest

import config
import eval as eval_mod


def _fake_chunks() -> list[dict]:
    return [
        {
            "file_path": "auth/jwt.py",
            "start_line": 10,
            "end_line": 30,
            "text": "File: auth/jwt.py | Symbol: verify\n...",
        },
        {
            "file_path": "db/client.py",
            "start_line": 1,
            "end_line": 20,
            "text": "File: db/client.py | Symbol: connect\n...",
        },
    ]


def test_is_hit_normalizes_paths():
    chunks = _fake_chunks()
    assert eval_mod.is_hit(["auth\\jwt.py"], chunks) is True
    assert eval_mod.is_hit(["./db/client.py"], chunks) is True
    assert eval_mod.is_hit(["missing.py"], chunks) is False


def test_extract_and_check_citations():
    answer = (
        "Tokens are verified in auth/jwt.py:12-20. "
        "Out of range ref: auth/jwt.py:5-40. "
        "Unknown file: fake.py:1-5."
    )
    citations = eval_mod.extract_citations(answer)
    assert citations == [
        ("auth/jwt.py", 12, 20),
        ("auth/jwt.py", 5, 40),
        ("fake.py", 1, 5),
    ]

    valid, total, invalid = eval_mod.check_citations_in_chunks(citations, _fake_chunks())
    assert valid == 1
    assert total == 3
    assert invalid == ["auth/jwt.py:5-40", "fake.py:1-5"]


def test_evaluate_retrieval_only_and_with_llm():
    questions = [
        {"question": "How is JWT verified?", "expected_files": ["auth/jwt.py"]},
        {"question": "Where is billing?", "expected_files": ["billing.py"]},
    ]

    def fake_search(query_vec, top_k=5, filters=None):
        return _fake_chunks()

    # Retrieval-only must not call Gemini.
    def fail_if_called(*args):
        raise AssertionError("Gemini should not be called without --with-llm")

    ret_only = eval_mod.evaluate(
        questions,
        repo="adhya",
        with_llm=False,
        embed_fn=lambda q: [0.0] * config.VECTOR_SIZE,
        search_fn=fake_search,
        generate_fn=fail_if_called,
    )
    assert ret_only["hits"] == 1
    assert ret_only["total_questions"] == 2
    assert ret_only["hit_rate_at_5"] == 0.5
    assert ret_only["llm_model"] is None
    assert len(ret_only["failed_questions"]) == 1
    assert ret_only["failed_questions"][0]["retrieved_files"] == ["auth/jwt.py", "db/client.py"]

    # With LLM: first answer has 1 valid citation, second has no citations.
    answers = iter(["See auth/jwt.py:10-25.", "Not enough context."])
    with_llm = eval_mod.evaluate(
        questions,
        repo="adhya",
        with_llm=True,
        embed_fn=lambda q: [0.0] * config.VECTOR_SIZE,
        search_fn=fake_search,
        generate_fn=lambda prompt, sys_inst, model: next(answers),
        sleep_fn=lambda _: None,
    )
    assert with_llm["llm_model"] == config.GEMINI_MODEL
    assert with_llm["total_citations"] == 1
    assert with_llm["valid_citations"] == 1
    assert with_llm["citation_accuracy"] == 1.0
    assert with_llm["answers_without_citations"] == 1


def test_call_with_retry_retries_rate_limit():
    attempts = 0
    sleeps: list[float] = []

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    result = eval_mod.call_with_retry(flaky, max_retries=3, base_delay=1.0, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_call_with_retry_does_not_retry_non_retryable():
    with pytest.raises(ValueError, match="bad input"):
        eval_mod.call_with_retry(
            lambda: (_ for _ in ()).throw(ValueError("bad input")),
            sleep_fn=lambda _: None,
        )
