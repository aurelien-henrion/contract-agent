"""Streamlit web UI for the contract agent.

Run it with:  uv run streamlit run streamlit_app.py  (the launcher at the project root)

* Assistant tab: chat with the LangGraph agent. Tool calls are shown in expanders,
  and every write proposal waits on an approval card (approve / edit / reject).
* Registry tab: the validated records, with dates computed by Python, and the audit log.

Streamlit re-runs this whole script after every click. What must survive a re-run
lives in `st.session_state` (one per browser session) or in `st.cache_resource`
(one per server process, shared by all users).

Tests (tests/test_app.py) inject fakes by monkeypatching `tools.default_services`
and `llm.get_chat_model`: that is why we call them through their module.
"""

import hmac
import json
import logging
import re
import uuid
from datetime import date

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import ValidationError

from contract_agent import llm, tools
from contract_agent.calculations import compute_status
from contract_agent.config import get_settings
from contract_agent.graph import build_graph
from contract_agent.schema import FIELD_NAMES, ContractRecord
from contract_agent.usage import BudgetExceededError, summarize_usage

logger = logging.getLogger(__name__)

# Public repository of the project
# (see "Before publishing" in README.md): the sidebar shows this link as a button.
GITHUB_URL = "https://github.com/aurelien-henrion/contract-agent"

INTRO = """Demo of a LangGraph agent on **60 public commercial contracts** from the CUAD
dataset. It searches clauses (RAG), extracts key fields, computes dates and deadlines in
Python, and asks a human to approve every write to the registry. Not legal advice.

Contracts and labels: [CUAD](https://www.atticusprojectai.org/cuad) by The Atticus Project,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."""

SETUP_MESSAGE = """The assistant is not available: **{error}**

To enable it, copy `.env.example` to `.env`, set `LLM_PROVIDER` (`azure_openai` or
`anthropic`) and the matching API keys, then restart the app.
You can still browse the **Registry** tab."""

EXAMPLE_QUESTIONS = [
    "What law governs C001?",
    "Extract the key fields of C005 and save them",
    "How many validated contracts are governed by New York law?",
    "Which contracts must receive a non-renewal notice in the next 90 days?",
]


# --- shared resources (created once per server process) ----------------------------


@st.cache_resource
def get_services() -> tools.Services:
    """Vector index + registry."""
    return tools.default_services()


@st.cache_resource
def get_checkpointer() -> InMemorySaver:
    """Keeps the state of every conversation (one per thread_id) in memory."""
    return InMemorySaver()


@st.cache_resource
def get_graph():
    """The compiled agent. Raises RuntimeError when no LLM is configured (not cached then)."""
    return build_graph(llm.get_chat_model(), get_services(), get_checkpointer())


# --- small helpers -------------------------------------------------------------------


def md_safe(text: str) -> str:
    """Make LLM or contract text safe to show as Markdown.

    * '$' is escaped, so that amounts like $1,000 are not rendered as LaTeX math;
    * images are turned into plain links: an image URL is loaded by the browser
      as soon as the page renders, so a prompt injection could use one to send
      data to an outside server.
    """
    text = re.sub(r"!\[([^\]]*)\]\(([^)]*)\)", r"[image: \1](\2)", text)
    return text.replace("$", "\\$")


def format_value(value) -> str:
    """Display a record value as short text in a table."""
    if value is None or value == []:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value)


def pending_proposals(state) -> list[dict]:
    """Write proposals waiting for a human decision (empty list if the graph is not paused)."""
    for item in state.interrupts:
        if isinstance(item.value, dict) and item.value.get("type") == "approval_request":
            return item.value["proposals"]
    return []


def make_decision(
    action: str, reviewer: str, comment: str, edited_json: str, proposed: dict
) -> tuple[dict | None, str | None]:
    """Turn the reviewer's input into the resume value expected by graph.ReviewDecision.

    Returns (decision, None) if the input is complete, else (None, message to show).
    """
    if not reviewer.strip():
        return None, "Enter your name first: it is recorded in the audit log."
    decision = {"action": action, "reviewer": reviewer.strip(), "comment": comment.strip() or None}
    if action == "reject" and not decision["comment"]:
        return None, "Explain in the comment why you reject the proposal."
    if action == "edit":
        try:
            edited = json.loads(edited_json)
        except json.JSONDecodeError as error:
            return None, f"The edited record is not valid JSON: {error}"
        if not isinstance(edited, dict):
            return None, "The edited record must be a JSON object."
        if edited.get("contract_id") != proposed.get("contract_id"):
            return None, "The contract_id cannot be changed."
        try:
            ContractRecord.model_validate(edited)
        except ValidationError as error:
            return None, f"The edited record is invalid: {error}"
        decision["edited_record"] = edited
    return decision, None


def run_graph(graph, graph_input, config: dict) -> None:
    """Run the agent until it answers or pauses for a review.

    Errors are stored in the session and shown after the re-run as a readable
    message (the full stack trace only goes to the server log).
    """
    try:
        with st.spinner("The agent is working..."):
            graph.invoke(graph_input, config)
    except BudgetExceededError as error:
        st.session_state.error = str(error)
    except GraphRecursionError:
        st.session_state.error = (
            "The agent stopped after too many steps without an answer. Try a more precise question."
        )
    except Exception as error:  # provider, network or tool error
        logger.exception("Agent run failed")
        st.session_state.error = f"The agent failed ({type(error).__name__}): {error}"


# --- page sections -------------------------------------------------------------------


def access_granted() -> bool:
    """Optional gate: if APP_ACCESS_CODE is set, ask for it before anything else."""
    expected = get_settings().app_access_code
    if not expected or st.session_state.get("access_granted"):
        return True
    code = st.text_input("Access code", type="password")
    if code:
        # compare_digest takes the same time for any input, so it leaks nothing.
        if hmac.compare_digest(code.encode(), expected.encode()):
            st.session_state.access_granted = True
            st.rerun()
        st.error("Wrong access code.")
    return False


def render_sidebar(services: tools.Services, model_ready: bool) -> None:
    """Model in use, today's token budget, index size and a link to the code."""
    settings = get_settings()
    with st.sidebar:
        st.header("Contract Agent")
        st.markdown(f"**Model:** `{settings.model_label if model_ready else 'not configured'}`")
        # The tracker reads today's total from data/usage.jsonl: no API key needed.
        used, limit = llm.get_usage_tracker().tokens_today, settings.max_daily_tokens
        st.progress(min(used / max(limit, 1), 1.0), text=f"Tokens today: {used:,} / {limit:,}")
        cost = sum(t["cost_usd"] for t in summarize_usage(settings.usage_log_path).values())
        st.caption(f"Estimated cost of all logged calls: {cost:.4f} USD")
        chunks = services.index.count()
        st.markdown(f"**Indexed chunks:** {chunks:,}")
        if chunks == 0:
            st.caption("The index is empty: run `uv run python scripts/ingest.py`.")
        st.link_button("Source code on GitHub", GITHUB_URL)


def render_tool_call(call: dict, result: ToolMessage | None) -> None:
    """One tool call, collapsed: its arguments and its result."""
    with st.expander(f"Tool: {call['name']}"):
        st.caption("Arguments")
        st.json(call["args"])
        st.caption("Result")
        if result is None:
            st.write("No result yet (waiting for a human decision, or the run failed).")
            return
        try:
            st.json(json.loads(result.content))
        except (TypeError, json.JSONDecodeError):
            st.text(str(result.content))


def render_history(messages: list) -> None:
    """The conversation: questions, answers, and each tool call in an expander."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    for message in messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(md_safe(message.text))
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                if message.text:
                    st.markdown(md_safe(message.text))
                for call in message.tool_calls:
                    render_tool_call(call, results.get(call["id"]))


def render_proposal(record: dict) -> None:
    """One proposed record: field table, fields to verify, evidence quotes."""
    name = md_safe(str(record.get("document_name") or "(no name)"))
    st.markdown(f"**{record.get('contract_id')}** - {name}")
    to_verify = record.get("to_verify") or []
    if to_verify:
        st.warning("Check these fields before approving: " + ", ".join(to_verify))
    rows = [
        {
            "field": name,
            "value": format_value(record.get(name)),
            "to verify": "CHECK" if name in to_verify else "",
        }
        for name in FIELD_NAMES
    ]
    st.table(rows, hide_index=True)
    for item in record.get("evidence") or []:
        quote = md_safe(str(item.get("quote", ""))).replace("\n", " ")
        st.markdown(f"*{item.get('field')}*\n> {quote}")


def render_review_card(graph, config: dict, proposals: list[dict]) -> None:
    """Approval card: show the proposal, collect a decision, resume the graph."""
    # One decision answers the whole request; "edit" applies to the first record.
    first = proposals[0]
    call_id = first["tool_call_id"]
    with st.container(border=True):
        st.subheader("Human review required")
        st.write("The agent wants to save this record. Nothing is written until you decide.")
        for proposal in proposals:
            render_proposal(proposal.get("record") or {})
        reviewer = st.text_input("Your name (recorded in the audit log)", key="reviewer")
        comment = st.text_input("Comment (required to reject)", key=f"comment_{call_id}")
        with st.expander("Edit the record before saving"):
            edited_json = st.text_area(
                "Record (JSON)",
                value=json.dumps(first.get("record") or {}, indent=2),
                height=400,
                key=f"edit_{call_id}",
            )
        action = None
        approve_col, edit_col, reject_col = st.columns(3)
        if approve_col.button("Approve", type="primary", key="approve"):
            action = "approve"
        if edit_col.button("Save my edits", key="edit"):
            action = "edit"
        if reject_col.button("Reject", key="reject"):
            action = "reject"
        if action:
            decision, problem = make_decision(
                action, reviewer, comment, edited_json, first.get("record") or {}
            )
            if problem:
                st.error(problem)
            else:
                run_graph(graph, Command(resume=decision), config)
                st.rerun()


def example_buttons() -> str | None:
    """Clickable example questions; returns the one that was clicked, if any."""
    st.caption("Try an example:")
    columns = st.columns(2)
    clicked = None
    for i, question in enumerate(EXAMPLE_QUESTIONS):
        if columns[i % 2].button(question, key=f"example_{i}", width="stretch"):
            clicked = question
    return clicked


def render_assistant(graph, setup_error: str | None) -> None:
    """The chat with the agent, including the human-in-the-loop card."""
    if graph is None:
        st.warning(SETUP_MESSAGE.format(error=setup_error))
        return
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    state = graph.get_state(config)
    messages = state.values.get("messages", [])
    render_history(messages)

    proposals = pending_proposals(state)
    if proposals:
        render_review_card(graph, config, proposals)
        st.info("Approve, edit or reject the proposal above before asking something else.")
    question = example_buttons() if not messages else None
    # The chat input is disabled while a decision is pending.
    question = st.chat_input("Ask about the contracts", disabled=bool(proposals)) or question
    if question:
        run_graph(graph, {"messages": [HumanMessage(question)]}, config)
        st.rerun()


def render_registry(services: tools.Services) -> None:
    """Validated records with their computed status, then the latest audit entries."""
    records = services.registry.all_records()
    st.subheader(f"Validated contracts ({len(records)})")
    st.caption(
        "Status, current term end and notice deadline are computed by Python "
        "(calculations.compute_status) as of today from the validated fields, not by the LLM."
    )
    validations = services.registry.validations()
    rows = []
    for record in records:
        status = compute_status(record, date.today()).to_dict()
        rows.append(
            {
                "contract": record.contract_id,
                "document name": record.document_name,
                "governing law": record.governing_law,
                "status": status["status"],
                "current term end": status["current_term_end"],
                "notice deadline": status["notice_deadline"],
                "validated by": validations.get(record.contract_id, {}).get("validated_by"),
                "fields to verify": ", ".join(record.to_verify),
            }
        )
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No validated contract yet: validate one from the Assistant tab.")
    st.subheader("Latest audit log entries")
    st.dataframe(services.registry.audit_log(limit=20), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Contract Agent", layout="wide")
    st.title("Contract Agent")
    if not access_granted():
        st.stop()
    st.markdown(INTRO)
    if "thread_id" not in st.session_state:  # one conversation per browser session
        st.session_state.thread_id = str(uuid.uuid4())

    services = get_services()
    try:
        graph, setup_error = get_graph(), None
    except RuntimeError as error:  # no LLM configured: the Registry tab still works
        graph, setup_error = None, str(error)
    render_sidebar(services, model_ready=graph is not None)
    assistant_tab, registry_tab = st.tabs(["Assistant", "Registry"])
    with assistant_tab:
        render_assistant(graph, setup_error)
    with registry_tab:
        render_registry(services)


# The entry point is streamlit_app.py, which imports this module and calls main()
# (its docstring explains why not `streamlit run src/contract_agent/app.py`).
# The guard keeps imports of this module (tests, the launcher) free of side effects.
if __name__ == "__main__":
    main()
