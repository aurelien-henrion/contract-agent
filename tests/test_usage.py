"""Tests for the token usage log and the daily budget cap."""

import json

import pytest
from fakes import ScriptedChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from contract_agent.usage import BudgetExceededError, UsageTracker, summarize_usage


def fake_result(input_tokens: int, output_tokens: int) -> LLMResult:
    """What LangChain passes to `on_llm_end` after one chat model call."""
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def read_log(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_tokens_are_logged_from_usage_metadata(tmp_path):
    log = tmp_path / "usage.jsonl"
    tracker = UsageTracker(log, max_daily_tokens=1_000_000, model_label="test:model")

    tracker.on_llm_end(fake_result(1200, 300))

    [entry] = read_log(log)
    assert entry["model"] == "test:model"
    assert (entry["input_tokens"], entry["output_tokens"]) == (1200, 300)
    assert entry["cost_usd"] is None  # no prices given: no cost estimate
    assert tracker.tokens_today == 1500


def test_cost_is_computed_when_prices_are_given(tmp_path):
    log = tmp_path / "usage.jsonl"
    # 4 USD per million input tokens, 20 USD per million output tokens.
    tracker = UsageTracker(log, 1_000_000, "test:model", prices=(4.0, 20.0))

    tracker.on_llm_end(fake_result(1000, 500))

    # 1000 * 4 / 1e6 + 500 * 20 / 1e6 = 0.004 + 0.010
    assert read_log(log)[0]["cost_usd"] == pytest.approx(0.014)


def test_budget_exceeded_blocks_the_next_call(tmp_path):
    tracker = UsageTracker(tmp_path / "usage.jsonl", max_daily_tokens=100, model_label="m")

    tracker.on_chat_model_start({}, [])  # under budget: allowed
    tracker.on_llm_end(fake_result(60, 40))  # now exactly at the budget

    with pytest.raises(BudgetExceededError):
        tracker.on_chat_model_start({}, [])


def test_budget_survives_a_restart(tmp_path):
    log = tmp_path / "usage.jsonl"
    UsageTracker(log, 100, "m").on_llm_end(fake_result(80, 30))

    # A new tracker (e.g. after restarting the app) reads today's total from the log.
    restarted = UsageTracker(log, 100, "m")
    assert restarted.tokens_today == 110
    with pytest.raises(BudgetExceededError):
        restarted.on_chat_model_start({}, [])


def test_tracker_works_as_a_langchain_callback(tmp_path):
    log = tmp_path / "usage.jsonl"
    tracker = UsageTracker(log, max_daily_tokens=100, model_label="m")
    answer = AIMessage(
        content="hi", usage_metadata={"input_tokens": 70, "output_tokens": 30, "total_tokens": 100}
    )
    model = ScriptedChatModel(responses=[answer, answer])

    model.invoke("hello", config={"callbacks": [tracker]})
    assert read_log(log)[0]["input_tokens"] == 70

    # The budget is now reached: LangChain must not swallow the error.
    with pytest.raises(BudgetExceededError):
        model.invoke("hello again", config={"callbacks": [tracker]})
    assert model.position == 1  # the second call never reached the model


def test_summarize_usage_totals_per_model(tmp_path):
    log = tmp_path / "usage.jsonl"
    priced = UsageTracker(log, 1_000_000, "anthropic:x", prices=(4.0, 20.0))
    free = UsageTracker(log, 1_000_000, "azure_openai:y")
    priced.on_llm_end(fake_result(1000, 500))
    priced.on_llm_end(fake_result(2000, 0))
    free.on_llm_end(fake_result(10, 5))

    totals = summarize_usage(log)

    assert totals["anthropic:x"]["calls"] == 2
    assert totals["anthropic:x"]["input_tokens"] == 3000
    assert totals["anthropic:x"]["output_tokens"] == 500
    assert totals["anthropic:x"]["cost_usd"] == pytest.approx(0.014 + 0.008)
    assert totals["azure_openai:y"] == {
        "calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.0,
    }


def test_summarize_usage_without_log_is_empty(tmp_path):
    assert summarize_usage(tmp_path / "missing.jsonl") == {}
