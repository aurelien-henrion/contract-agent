"""Tests for the LangGraph agent, focused on the human-in-the-loop guarantee:
no write to the registry can happen before a human approves it.

The LLM is replaced by `ScriptedChatModel`: each test scripts the AI messages
(tool calls, final answer) and checks what the graph does with them.
"""

import json
from datetime import date

import pytest
from fakes import ScriptedChatModel, tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import ValidationError

from contract_agent.corpus import load_contract_text
from contract_agent.extraction import check_record, validate_extraction
from contract_agent.graph import RECURSION_LIMIT, _answer_unanswered_tool_calls, build_graph
from contract_agent.schema import ContractRecord, ExtractedFields

CONFIG = {"configurable": {"thread_id": "test-thread"}}

# The record the (scripted) LLM asks to save.
PROPOSED = {
    "contract_id": "C001",
    "document_name": "ENDORSEMENT AGREEMENT",
    "parties": ["TOM WATSON", "ADAMS GOLF, LTD."],
    "agreement_date": "2005-01-13",
    "governing_law": "Kansas",
    "to_verify": ["expiration_date"],
}


def checked(record: dict) -> ContractRecord:
    """What human_review shows and saves: the record after the Python re-check."""
    return check_record(ContractRecord.model_validate(record), load_contract_text("C001"))


def calls_tool(name: str, args: dict, call_id: str) -> AIMessage:
    """An AI message that asks to call one tool."""
    return AIMessage(content="", tool_calls=[tool_call(name, args, call_id)])


def ask_to_save(record: dict = PROPOSED, call_id: str = "call_save") -> AIMessage:
    """An AI message that requests the write tool."""
    return calls_tool("save_contract_record", {"record": record}, call_id)


def start(services, responses: list[AIMessage], question: str = "Please save C001."):
    """Build the graph with a scripted model and send the first user message."""
    model = ScriptedChatModel(responses=responses)
    graph = build_graph(model, services, today=lambda: date(2026, 10, 20))
    result = graph.invoke({"messages": [HumanMessage(question)]}, CONFIG)
    return graph, model, result


def last_tool_messages(model: ScriptedChatModel) -> list[ToolMessage]:
    """The tool results the model received in its latest call."""
    return [m for m in model.seen[-1] if isinstance(m, ToolMessage)]


# --- read-only path ---------------------------------------------------------------


def test_read_only_tool_path_ends_without_interrupt(services):
    services.registry.save_record(ContractRecord(contract_id="C001", governing_law="Kansas"), "t")
    graph, model, result = start(
        services,
        [
            calls_tool("query_registry", {"governing_law": "kansas"}, "call_1"),
            AIMessage(content="One contract is governed by Kansas law: C001."),
        ],
        question="How many contracts are governed by Kansas law?",
    )

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "One contract is governed by Kansas law: C001."
    assert graph.get_state(CONFIG).next == ()
    # The tool result went back to the model, with the exact count from Python.
    # (Unpacking into a one-item list also checks that there is exactly one.)
    [tool_message] = last_tool_messages(model)
    assert tool_message.tool_call_id == "call_1"
    assert json.loads(tool_message.content)["count"] == 1
    # The system prompt tells the model the date and the corpus size.
    system = model.seen[0][0]
    assert isinstance(system, SystemMessage)
    assert "Today is 2026-10-20" in system.content
    assert "60 commercial" in system.content
    # Only the seed write exists: the read path wrote nothing.
    assert len(services.registry.audit_log()) == 1


def test_answer_without_tool_call_ends_immediately(services):
    graph, model, result = start(services, [AIMessage(content="Hello!")], question="Hi")
    assert result["messages"][-1].content == "Hello!"
    assert model.position == 1


def test_unknown_contract_id_returns_an_error_to_the_model(services):
    graph, model, result = start(
        services,
        [
            calls_tool("search_clauses", {"query": "governing law", "contract_id": "C999"}, "c1"),
            AIMessage(content="C999 does not exist."),
        ],
    )
    # The graph did not crash: the error became a tool message the model could read.
    [tool_message] = last_tool_messages(model)
    assert tool_message.tool_call_id == "c1"
    assert tool_message.status == "error"
    assert "Unknown contract_id 'C999'" in tool_message.content
    assert result["messages"][-1].content == "C999 does not exist."


def test_status_of_unvalidated_contract_is_an_error_payload(services):
    graph, model, result = start(
        services,
        [
            calls_tool("get_contract_status", {"contract_id": "C001"}, "c1"),
            AIMessage(content="C001 is not validated yet."),
        ],
    )
    [tool_message] = last_tool_messages(model)
    assert "no validated record" in json.loads(tool_message.content)["error"]


# --- the write gate ---------------------------------------------------------------------


def test_save_request_interrupts_and_writes_nothing(services):
    graph, model, result = start(services, [ask_to_save(), AIMessage(content="Done.")])

    # The graph paused in human_review with the proposal for the reviewer.
    [pending] = result["__interrupt__"]
    assert pending.value == {
        "type": "approval_request",
        "proposals": [
            {"tool_call_id": "call_save", "record": checked(PROPOSED).model_dump(mode="json")}
        ],
    }
    # PROPOSED has no evidence quotes: Python flags the fields that lack one.
    shown = pending.value["proposals"][0]["record"]
    assert {"agreement_date", "governing_law", "expiration_date"} <= set(shown["to_verify"])
    state = graph.get_state(CONFIG)
    assert state.next == ("human_review",)
    assert len(state.interrupts) == 1
    # NOTHING was written or logged, and the model was not called again.
    assert services.registry.get_record("C001") is None
    assert services.registry.all_records() == []
    assert services.registry.audit_log() == []
    assert model.position == 1


def test_approve_writes_exactly_once_with_the_reviewer_name(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Saved.")])
    result = graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)

    assert "__interrupt__" not in result
    # What is saved is exactly the checked record the reviewer saw.
    assert services.registry.get_record("C001") == checked(PROPOSED)
    [entry] = services.registry.audit_log()
    assert (entry["actor"], entry["action"], entry["contract_id"]) == (
        "alice",
        "save_record",
        "C001",
    )
    assert json.loads(entry["details"])["action"] == "approve"
    # The model learns that the record was saved, and by whom.
    [tool_message] = last_tool_messages(model)
    assert tool_message.tool_call_id == "call_save"
    assert tool_message.content == "Saved C001, validated by alice."
    assert result["messages"][-1].content == "Saved."


def test_reject_writes_nothing_and_logs_the_rejection(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Understood.")])
    graph.invoke(
        Command(resume={"action": "reject", "reviewer": "bob", "comment": "wrong dates"}), CONFIG
    )

    assert services.registry.get_record("C001") is None
    [entry] = services.registry.audit_log()
    assert (entry["actor"], entry["action"], entry["contract_id"]) == (
        "bob",
        "reject_proposal",
        "C001",
    )
    assert json.loads(entry["details"]) == {"comment": "wrong dates"}
    [tool_message] = last_tool_messages(model)
    assert tool_message.tool_call_id == "call_save"
    assert "Rejected by bob" in tool_message.content
    assert "Nothing was saved" in tool_message.content


def test_edit_writes_the_edited_record(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Saved.")])
    edited = {**PROPOSED, "governing_law": "Delaware", "to_verify": []}
    graph.invoke(
        Command(resume={"action": "edit", "reviewer": "carol", "edited_record": edited}), CONFIG
    )

    saved = services.registry.get_record("C001")
    assert saved.governing_law == "Delaware"
    assert saved.to_verify == []
    [entry] = services.registry.audit_log()
    assert entry["actor"] == "carol"
    assert json.loads(entry["details"])["action"] == "edit"
    [tool_message] = last_tool_messages(model)
    assert "with the reviewer's corrections" in tool_message.content


def test_edit_with_an_invalid_record_writes_nothing(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Not saved.")])
    edited = {**PROPOSED, "agreement_date": "not a date"}
    graph.invoke(
        Command(resume={"action": "edit", "reviewer": "carol", "edited_record": edited}), CONFIG
    )

    assert services.registry.get_record("C001") is None
    assert services.registry.audit_log() == []
    [tool_message] = last_tool_messages(model)
    assert tool_message.content.startswith("Not saved: the record is invalid")


def test_edit_that_changes_the_contract_id_writes_nothing(services):
    # The reviewer did not approve the original proposal as it is, so it must not be
    # saved in place of the edit (and the edit cannot silently move to another id).
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Not saved.")])
    edited = {**PROPOSED, "contract_id": "C002", "governing_law": "Delaware"}
    graph.invoke(
        Command(resume={"action": "edit", "reviewer": "carol", "edited_record": edited}), CONFIG
    )

    assert services.registry.all_records() == []
    [tool_message] = last_tool_messages(model)
    assert tool_message.content == "Not saved: the edited record must keep contract_id 'C001'."


def test_approving_an_invalid_proposal_writes_nothing(services):
    bad = {**PROPOSED, "expiration_date": "next year"}
    graph, model, _ = start(services, [ask_to_save(bad), AIMessage(content="Not saved.")])
    graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)

    assert services.registry.all_records() == []
    assert last_tool_messages(model)[0].content.startswith("Not saved")


def test_invalid_decision_is_refused_and_can_be_answered_again(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Saved.")])

    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={"action": "maybe"}), CONFIG)
    # Still paused, still nothing written.
    assert graph.get_state(CONFIG).next == ("human_review",)
    assert services.registry.audit_log() == []

    graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)
    assert services.registry.get_record("C001") is not None
    assert len(services.registry.audit_log()) == 1


# --- mixed tool calls ---------------------------------------------------------------------------


def test_mixed_read_and_write_calls_get_one_answer_each(services):
    # One AI message with two tool calls: a read and a write.
    mixed = AIMessage(
        content="",
        tool_calls=[
            tool_call("list_contracts", {"name_contains": "endorsement"}, "call_read"),
            tool_call("save_contract_record", {"record": PROPOSED}, "call_write"),
        ],
    )
    graph, model, result = start(services, [mixed, AIMessage(content="Done.")])

    # Any write in the message sends the whole message to human review.
    assert "__interrupt__" in result
    assert services.registry.audit_log() == []

    graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)

    answers = {m.tool_call_id: m for m in last_tool_messages(model)}
    assert set(answers) == {"call_read", "call_write"}
    # Reads are not run during a review (code after interrupt() must not fail):
    # the model is told so and can call the tool again.
    assert answers["call_read"].content.startswith("Not run")
    assert answers["call_write"].content == "Saved C001, validated by alice."
    assert len(services.registry.audit_log()) == 1


def test_mixed_call_with_a_failing_read_still_answers_every_call(services):
    mixed = AIMessage(
        content="",
        tool_calls=[
            tool_call("search_clauses", {"query": "law", "contract_id": "C999"}, "call_read"),
            tool_call("save_contract_record", {"record": PROPOSED}, "call_write"),
        ],
    )
    graph, model, _ = start(services, [mixed, AIMessage(content="Done.")])
    graph.invoke(Command(resume={"action": "reject", "reviewer": "bob"}), CONFIG)

    answers = {m.tool_call_id: m.content for m in last_tool_messages(model)}
    assert set(answers) == {"call_read", "call_write"}
    assert answers["call_read"].startswith("Not run")
    assert "Rejected by bob" in answers["call_write"]
    assert services.registry.all_records() == []


# --- full flow: extract, then save after approval ------------------------------------------------


def test_extract_then_save_after_approval(services):
    text = load_contract_text("C001")
    services.index.index_contract("C001", text)
    proposal = ExtractedFields.model_validate(
        {
            "document_name": "ENDORSEMENT AGREEMENT",
            "parties": ["TOM WATSON", "ADAMS GOLF, LTD."],
            "agreement_date": "2005-01-13",
            "effective_date": None,
            "expiration_date": None,
            "initial_term": None,
            "perpetual": False,
            "auto_renewal": False,
            "renewal_term": None,
            "notice_period_to_terminate_renewal": None,
            "governing_law": "Kansas",
            "termination_for_convenience": False,
            "exclusivity": False,
            "non_compete": False,
            "cap_on_liability": False,
            "minimum_commitment": False,
            "evidence": [
                {"field": "agreement_date", "quote": "entered into on January 13, 2005"},
                {
                    "field": "governing_law",
                    "quote": "governed and construed according to the laws of the State of Kansas",
                },
            ],
            "uncertain_fields": [],
        }
    )
    # The extraction tool uses its own scripted model, which returns the proposal.
    services.extraction_model = ScriptedChatModel(
        responses=[calls_tool("ExtractedFields", proposal.model_dump(), "x1")]
    )
    # What the tool will return (validation is deterministic, so we can compute it).
    expected = validate_extraction(proposal, "C001", text).model_dump(mode="json")

    extract = calls_tool("extract_contract_fields", {"contract_id": "C001"}, "call_extract")
    # The agent extracts, then asks to save the record exactly as returned.
    graph, model, result = start(
        services, [extract, ask_to_save(expected), AIMessage(content="C001 is saved.")]
    )

    # The extraction ran and returned a proposal, but the graph stopped before the write.
    extraction = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert json.loads(extraction.content)["saved"] is False
    assert json.loads(extraction.content)["record"] == expected
    assert "__interrupt__" in result
    assert services.registry.all_records() == []

    graph.invoke(Command(resume={"action": "approve", "reviewer": "dave"}), CONFIG)
    saved = services.registry.get_record("C001")
    assert saved.governing_law == "Kansas"
    assert saved.agreement_date == date(2005, 1, 13)
    assert services.registry.audit_log()[0]["actor"] == "dave"


def test_edit_without_a_corrected_record_writes_nothing(services):
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Not saved.")])
    graph.invoke(Command(resume={"action": "edit", "reviewer": "carol"}), CONFIG)

    assert services.registry.get_record("C001") is None
    [tool_message] = last_tool_messages(model)
    assert tool_message.content.startswith("Not saved: an 'edit' decision must include")


# --- the review re-checks what the LLM retyped ------------------------------------------------


def test_review_rechecks_a_record_retyped_by_the_llm(services):
    # The LLM "forgets" the flags and invents a quote when it retypes the record.
    retyped = {
        **PROPOSED,
        "to_verify": [],
        "evidence": [{"field": "governing_law", "quote": "This text is not in the contract."}],
    }
    graph, _, result = start(services, [ask_to_save(retyped), AIMessage(content="Saved.")])

    shown = result["__interrupt__"][0].value["proposals"][0]["record"]
    assert shown["evidence"] == []  # the invented quote is dropped
    assert "governing_law" in shown["to_verify"]  # and the field is flagged again

    graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)
    assert "governing_law" in services.registry.get_record("C001").to_verify


@pytest.mark.parametrize(
    "record", ["not a record", {**PROPOSED, "contract_id": "C999"}, {"parties": ["A"]}]
)
def test_invalid_proposal_is_refused_without_asking_the_reviewer(services, record):
    graph, model, result = start(services, [ask_to_save(record), AIMessage(content="Sorry.")])

    assert "__interrupt__" not in result  # nothing to approve: no pause
    assert graph.get_state(CONFIG).next == ()
    [tool_message] = last_tool_messages(model)
    assert tool_message.content.startswith("Not saved: invalid record")
    assert services.registry.audit_log() == []


def test_failing_save_is_reported_and_the_decision_is_not_replayed(services, monkeypatch):
    def broken_save(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(services.registry, "save_record", broken_save)
    graph, model, _ = start(services, [ask_to_save(), AIMessage(content="Not saved.")])
    graph.invoke(Command(resume={"action": "approve", "reviewer": "alice"}), CONFIG)

    # The run finished normally: the review is over, nothing is pending.
    assert graph.get_state(CONFIG).next == ()
    [tool_message] = last_tool_messages(model)
    assert tool_message.content.startswith("Not saved:")
    assert "disk full" in tool_message.content


# --- robustness of the conversation ------------------------------------------------------------


def test_unanswered_tool_call_gets_an_error_answer_before_the_model_sees_it():
    history = [
        HumanMessage("first question"),
        AIMessage(content="", tool_calls=[tool_call("list_contracts", {}, "lost")]),
        HumanMessage("second question"),
    ]
    repaired = _answer_unanswered_tool_calls(history)
    assert [type(m).__name__ for m in repaired] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    assert repaired[2].tool_call_id == "lost"
    assert len(history) == 3  # the saved history itself is not modified


def test_malformed_tool_call_goes_back_to_the_model(services):
    broken = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "search_clauses", "args": "{bad json", "id": "bad", "error": "JSON"}
        ],
    )
    graph, model, result = start(services, [broken, AIMessage(content="Here you are.")])

    assert result["messages"][-1].content == "Here you are."
    [tool_message] = last_tool_messages(model)
    assert tool_message.tool_call_id == "bad"
    assert "not valid JSON" in tool_message.content


def test_recursion_limit_stops_an_endless_tool_loop(services):
    loop = [calls_tool("list_contracts", {}, f"call_{i}") for i in range(100)]
    with pytest.raises(GraphRecursionError):
        start(services, loop, question="Loop forever.")
    # agent + tools = 2 steps per turn: the model was called about 12 times, not 100.
    assert RECURSION_LIMIT == 25
