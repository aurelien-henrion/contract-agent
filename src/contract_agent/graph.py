r"""The LangGraph agent.

The graph, built by hand so every step is visible:

    START -> agent --(no tool call)-------------------> END
               |  \--(read-only tool calls)--> tools --> agent
               |  \--(malformed tool call)---> agent
               \----(save_contract_record)---> human_review --> agent

* `agent` calls the LLM with the conversation and the tool descriptions;
* `tools` is LangGraph's ToolNode: it runs the read-only tools only;
* `human_review` re-checks the proposed record, then calls `interrupt()`: the
  graph stops, its state is saved by the checkpointer, and the application shows
  the proposed write to a human. The graph resumes with
  `Command(resume=<decision>)` and only then writes.

The safety guarantee comes from the graph's structure, not from the prompt: the
only code that writes to the registry is after `interrupt()` in `human_review`.
Even if the LLM ignored its instructions, a write could not happen unapproved.
And because the LLM retypes the record in its tool call, `human_review` runs the
Python checks again (extraction.check_record) before showing it: the reviewer
approves exactly the checked record that will be saved.
"""

from collections.abc import Callable
from datetime import date
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from contract_agent.corpus import load_contract_text, load_manifest
from contract_agent.extraction import check_record
from contract_agent.schema import ContractRecord
from contract_agent.tools import WRITE_TOOL_NAMES, Services, build_tools

# Maximum number of graph steps for one question (each agent or tool turn is a step).
# LangGraph's own default is about 10 000: far too many for a paid LLM in a loop.
RECURSION_LIMIT = 25

SYSTEM_PROMPT = """You are a contract analysis assistant. You work on {n_contracts} commercial
contracts from the public CUAD dataset (agreements filed with the US SEC). Today is {today}.

Rules:
1. Base every factual answer on tool results. Cite contract ids and short quotes from
   search_clauses or from the evidence of an extraction. If the tools do not give the answer,
   say you do not know.
2. Never do date arithmetic or counting yourself. Use get_contract_status for dates and
   query_registry for counts and lists: they are computed by Python.
3. get_contract_status and query_registry only see VALIDATED contracts (the registry). If a
   contract is not validated yet, say so and offer to extract it.
4. extract_contract_fields only returns a proposal. To store it, call save_contract_record with
   the record exactly as returned. A human reviewer approves, edits or rejects every write.
   Never say a record is saved before the tool result confirms it.
5. Point out the fields listed in to_verify.
6. Answer in the language of the user, concisely.
"""


class ReviewDecision(BaseModel):
    """What the human reviewer answers to an approval request."""

    action: Literal["approve", "edit", "reject"]
    reviewer: str = "reviewer"
    # For action == "edit": the corrected record (it replaces the proposed one).
    edited_record: dict | None = None
    comment: str | None = None


def build_graph(
    model: BaseChatModel,
    services: Services,
    checkpointer: BaseCheckpointSaver | None = None,
    today: Callable[[], date] = date.today,
):
    read_tools, write_tools = build_tools(services, today)
    # The model sees all tools, including the write tool it may *request*.
    model_with_tools = model.bind_tools(read_tools + write_tools)

    def agent(state: MessagesState) -> dict:
        system = SystemMessage(
            SYSTEM_PROMPT.format(n_contracts=len(load_manifest()), today=today().isoformat())
        )
        history = _answer_unanswered_tool_calls(state["messages"])
        response = model_with_tools.invoke([system, *history])
        return {"messages": [response]}

    def route_after_agent(
        state: MessagesState,
    ) -> Literal["agent", "tools", "human_review", "__end__"]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return END
        if any(call["name"] in WRITE_TOOL_NAMES for call in last.tool_calls):
            return "human_review"
        if last.tool_calls:
            return "tools"
        if last.invalid_tool_calls:  # malformed arguments: let the model try again
            return "agent"
        return END

    def human_review(state: MessagesState) -> dict:
        last: AIMessage = state["messages"][-1]

        # Before interrupt(): only pure reads, because LangGraph re-runs the node from
        # the top on resume. Re-check each proposed record with the same Python rules
        # as the extraction, so the reviewer sees what will really be saved.
        answers: dict[str, ToolMessage] = {}
        checked: dict[str, ContractRecord] = {}
        for call in last.tool_calls:
            if call["name"] not in WRITE_TOOL_NAMES:
                # Not run here: the code after interrupt() must not be able to fail.
                answers[call["id"]] = _tool_reply(
                    call, "Not run: read-only tools do not run during a review. Call it again."
                )
                continue
            try:
                checked[call["id"]] = _checked_proposal(call["args"])
            except (ValidationError, KeyError, TypeError) as error:
                answers[call["id"]] = _tool_reply(call, f"Not saved: invalid record. {error}")

        if checked:
            # The graph stops here. On resume, `interrupt` returns the reviewer's
            # decision, validated as a ReviewDecision.
            decision: ReviewDecision = interrupt(
                {
                    "type": "approval_request",
                    "proposals": [
                        {"tool_call_id": call_id, "record": record.model_dump(mode="json")}
                        for call_id, record in checked.items()
                    ],
                },
                response_schema=ReviewDecision,
            )
            for call in last.tool_calls:
                if call["id"] in checked:
                    answers[call["id"]] = _apply_write_decision(
                        call, checked[call["id"]], decision, services
                    )

        # One answer per tool call, in the order of the calls.
        return {"messages": [answers[call["id"]] for call in last.tool_calls]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    # Any tool error goes back to the LLM as a message (unknown id, bad date, provider
    # error...): the model can retry, and the history never keeps an unanswered call.
    builder.add_node("tools", ToolNode(read_tools, handle_tool_errors=True))
    builder.add_node("human_review", human_review)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, ["agent", "tools", "human_review", END]
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("human_review", "agent")
    # The checkpointer stores the state after each step: it is what makes
    # `interrupt` possible (pause now, resume later) and keeps one history per thread_id.
    graph = builder.compile(checkpointer=checkpointer or InMemorySaver())
    return graph.with_config(recursion_limit=RECURSION_LIMIT)


def _tool_reply(call: dict, text: str) -> ToolMessage:
    return ToolMessage(content=text, tool_call_id=call["id"], name=call["name"])


def _answer_unanswered_tool_calls(messages: list) -> list:
    """Copy of the history in which every tool call has an answer.

    A run that stopped between a tool call and its result (step limit, crash) or a
    tool call with malformed arguments leaves a call without a ToolMessage, and both
    providers then reject the whole conversation. We add a short error answer right
    after that AI message, only in what is sent to the model.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    repaired = []
    for message in messages:
        repaired.append(message)
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["id"] not in answered:
                repaired.append(_tool_reply(call, "Error: this tool call did not complete."))
        for call in message.invalid_tool_calls:
            if call.get("id") and call["id"] not in answered:
                repaired.append(
                    ToolMessage(
                        content="Error: the arguments were not valid JSON. Try again.",
                        tool_call_id=call["id"],
                        name=call.get("name") or "unknown",
                    )
                )
    return repaired


def _checked_proposal(args: dict) -> ContractRecord:
    """Validate the record of a save_contract_record call and re-run the Python checks."""
    record = ContractRecord.model_validate(args["record"])
    return check_record(record, load_contract_text(record.contract_id))


def _apply_write_decision(
    call: dict, record: ContractRecord, decision: ReviewDecision, services: Services
) -> ToolMessage:
    """Perform (or refuse) one save according to the decision. Never raises.

    `record` is the checked proposal the reviewer saw. An edit replaces it with the
    reviewer's own version, saved as typed (the reviewer is the authority).
    """

    def reply(text: str) -> ToolMessage:
        return _tool_reply(call, text)

    try:
        if decision.action == "reject":
            services.registry.log_event(
                decision.reviewer,
                "reject_proposal",
                record.contract_id,
                {"comment": decision.comment},
            )
            return reply(
                f"Rejected by {decision.reviewer}. Nothing was saved. "
                f"Comment: {decision.comment or '-'}"
            )
        to_save = record
        if decision.action == "edit":
            if not decision.edited_record:
                return reply("Not saved: an 'edit' decision must include the corrected record.")
            to_save = ContractRecord.model_validate(decision.edited_record)
            if to_save.contract_id != record.contract_id:
                return reply(
                    f"Not saved: the edited record must keep contract_id {record.contract_id!r}."
                )
        services.registry.save_record(
            to_save,
            validated_by=decision.reviewer,
            details={"action": decision.action, "comment": decision.comment},
        )
    except ValidationError as error:
        return reply(f"Not saved: the record is invalid ({error.error_count()} errors): {error}")
    except Exception as error:  # e.g. a database error: report it, never re-raise here
        return reply(f"Not saved: {error!r}")
    edited = " with the reviewer's corrections" if decision.action == "edit" else ""
    return reply(f"Saved {to_save.contract_id}{edited}, validated by {decision.reviewer}.")
