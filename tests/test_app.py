"""Tests of the Streamlit UI with Streamlit's AppTest (no browser, no network, no API key).

The app gets its resources from `tools.default_services()` and `llm.get_chat_model()`.
We monkeypatch both to inject an in-memory registry, an offline vector index and
a scripted chat model, then drive the page like a user would (type, click).
"""

import json
from pathlib import Path

import pytest
import streamlit as st
from fakes import ScriptedChatModel, tool_call
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from contract_agent import llm, tools
from contract_agent.app import make_decision
from contract_agent.config import get_settings
from contract_agent.corpus import load_contract_text
from contract_agent.schema import ContractRecord
from contract_agent.tools import Services

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"

RECORD = {
    "contract_id": "C001",
    "document_name": "ENDORSEMENT AGREEMENT",
    "governing_law": "California",
    "auto_renewal": False,
    "evidence": [{"field": "governing_law", "quote": "governed by the laws of California"}],
    "to_verify": ["initial_term"],
}


def _clear_caches() -> None:
    get_settings.cache_clear()
    llm.get_usage_tracker.cache_clear()
    st.cache_resource.clear()


@pytest.fixture
def app_services(services, tmp_path, monkeypatch) -> Services:
    """Hermetic settings; the app gets conftest's in-memory `services` as its resources."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_ACCESS_CODE", "")  # empty = no gate, even if a .env sets one
    monkeypatch.setenv("MAX_DAILY_TOKENS", "1000")
    _clear_caches()
    monkeypatch.setattr(tools, "default_services", lambda: services)
    yield services
    _clear_caches()


def start_app(monkeypatch, responses: list[AIMessage], **model_kwargs) -> AppTest:
    """Run the app with a scripted model that returns `responses` in order."""
    model = ScriptedChatModel(responses=responses, **model_kwargs)
    monkeypatch.setattr(llm, "get_chat_model", lambda: model)
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception
    return at


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    return at


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def save_call() -> AIMessage:
    return AIMessage(
        content="", tool_calls=[tool_call("save_contract_record", {"record": RECORD}, "call_1")]
    )


def test_renders_without_llm_and_shows_registry(app_services, monkeypatch):
    app_services.registry.save_record(
        ContractRecord(contract_id="C002", governing_law="Delaware"), validated_by="alice"
    )

    def no_model():
        raise RuntimeError("Missing ANTHROPIC_API_KEY in .env")

    monkeypatch.setattr(llm, "get_chat_model", no_model)
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()

    assert not at.exception
    assert at.title[0].value == "Contract Agent"
    assert "CC BY 4.0" in markdown_text(at)
    assert ".env.example" in at.warning[0].value
    assert len(at.chat_input) == 0  # no chat without a model
    table = at.dataframe[0].value
    assert list(table["contract"]) == ["C002"]
    assert list(table["validated by"]) == ["alice"]


def test_question_shows_tool_call_and_answer(app_services, monkeypatch):
    app_services.index.index_contract("C001", load_contract_text("C001"))
    at = start_app(
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(
                        "search_clauses", {"query": "governing law", "contract_id": "C001"}, "c1"
                    )
                ],
            ),
            AIMessage(content="C001 is governed by the laws of California."),
        ],
    )
    ask(at, "What law governs C001?")

    assert "What law governs C001?" in markdown_text(at)
    assert "C001 is governed by the laws of California." in markdown_text(at)
    assert "Tool: search_clauses" in [e.label for e in at.expander]


def test_example_button_asks_the_question(app_services, monkeypatch):
    at = start_app(monkeypatch, [AIMessage(content="Scripted answer.")])
    at.button(key="example_0").click().run()

    assert "What law governs C001?" in markdown_text(at)
    assert "Scripted answer." in markdown_text(at)


def test_approve_writes_the_record(app_services, monkeypatch):
    at = start_app(monkeypatch, [save_call(), AIMessage(content="C001 is saved.")])
    ask(at, "Extract C001 and save it")

    # The graph is paused: the card is shown, the chat is disabled, nothing is written.
    assert "Human review required" in [s.value for s in at.subheader]
    assert "initial_term" in at.warning[0].value
    assert at.chat_input[0].proto.disabled
    assert app_services.registry.get_record("C001") is None

    at.button(key="approve").click().run()  # no reviewer name yet
    assert "Enter your name" in at.error[0].value
    assert app_services.registry.get_record("C001") is None

    at.text_input(key="reviewer").input("Alice")
    at.button(key="approve").click().run()
    assert not at.exception
    assert app_services.registry.get_record("C001").governing_law == "California"
    assert app_services.registry.audit_log()[0]["actor"] == "Alice"
    assert "C001 is saved." in markdown_text(at)
    assert "Human review required" not in [s.value for s in at.subheader]
    assert not at.chat_input[0].proto.disabled


def test_reject_writes_nothing(app_services, monkeypatch):
    at = start_app(monkeypatch, [save_call(), AIMessage(content="Nothing was saved.")])
    ask(at, "Extract C001 and save it")
    at.text_input(key="reviewer").input("Bob")

    at.button(key="reject").click().run()  # a comment is required to reject
    assert "comment" in at.error[0].value

    at.text_input(key="comment_call_1").input("Wrong governing law")
    at.button(key="reject").click().run()
    assert not at.exception
    assert app_services.registry.all_records() == []
    entry = app_services.registry.audit_log()[0]
    assert (entry["actor"], entry["action"]) == ("Bob", "reject_proposal")
    assert "Nothing was saved." in markdown_text(at)


def test_edit_saves_the_corrected_record(app_services, monkeypatch):
    at = start_app(monkeypatch, [save_call(), AIMessage(content="Saved with your edits.")])
    ask(at, "Extract C001 and save it")
    at.text_input(key="reviewer").input("Carol")

    at.text_area(key="edit_call_1").input("{not json")
    at.button(key="edit").click().run()
    assert "not valid JSON" in at.error[0].value

    at.text_area(key="edit_call_1").input(json.dumps({**RECORD, "governing_law": "New York"}))
    at.button(key="edit").click().run()
    assert not at.exception
    assert app_services.registry.get_record("C001").governing_law == "New York"


def test_budget_error_is_shown_readably(app_services, monkeypatch):
    monkeypatch.setenv("MAX_DAILY_TOKENS", "0")  # budget already reached
    _clear_caches()
    at = start_app(
        monkeypatch, [AIMessage(content="never sent")], callbacks=[llm.get_usage_tracker()]
    )
    ask(at, "What law governs C001?")

    assert "Daily token budget reached" in at.error[0].value


def test_access_code_gate(app_services, monkeypatch):
    monkeypatch.setenv("APP_ACCESS_CODE", "secret")
    _clear_caches()
    at = start_app(monkeypatch, [])

    assert len(at.tabs) == 0  # nothing but the code field is shown
    at.text_input[0].input("wrong").run()
    assert "Wrong access code." in at.error[0].value

    at.text_input[0].input("secret").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Assistant", "Registry"]


def test_make_decision_checks_the_edited_record():
    proposed = {"contract_id": "C001"}
    decision, problem = make_decision("approve", " Alice ", "", "", proposed)
    assert problem is None
    assert decision == {"action": "approve", "reviewer": "Alice", "comment": None}

    _, problem = make_decision("edit", "Alice", "", '{"contract_id": "C999"}', proposed)
    assert problem == "The contract_id cannot be changed."
    _, problem = make_decision(
        "edit", "Alice", "", '{"contract_id": "C001", "perpetual": "x"}', proposed
    )
    assert problem.startswith("The edited record is invalid")


def test_md_safe_neutralises_images_and_dollars():
    from contract_agent.app import md_safe

    # An image would be loaded by the browser as soon as the page renders.
    assert md_safe("![x](https://evil.example/?d=1)") == "[image: x](https://evil.example/?d=1)"
    assert md_safe("Pay $5") == r"Pay \$5"
