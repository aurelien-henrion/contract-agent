"""The agent's tools.

Read-only tools (safe, executed by the graph's ToolNode):
* list_contracts         - what is in the corpus, and what is already validated;
* search_clauses         - semantic search in the vector index (RAG);
* extract_contract_fields- LLM extraction + Python validation, returns a *proposal*;
* get_contract_status    - deterministic dates for one validated contract;
* query_registry         - deterministic filters and counts over validated contracts.

Write tool (gated):
* save_contract_record   - the model can *request* it, but its body never runs:
  the graph routes any call to it to the `human_review` node, which pauses for a
  human decision and performs the write itself (see graph.py).

The docstrings matter: they are sent to the LLM as the tool descriptions.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

from contract_agent.calculations import compute_status, parse_date
from contract_agent.config import get_settings
from contract_agent.corpus import load_manifest
from contract_agent.extraction import extract_contract
from contract_agent.registry import Registry
from contract_agent.schema import ContractRecord
from contract_agent.vector_store import ClauseIndex

WRITE_TOOL_NAMES = {"save_contract_record"}


@dataclass
class Services:
    """Everything the tools need, injected so that tests can use fakes."""

    index: ClauseIndex
    registry: Registry
    # Model used *inside* extract_contract_fields; None means "the configured one".
    extraction_model: BaseChatModel | None = None


def default_services() -> Services:
    settings = get_settings()
    return Services(ClauseIndex(settings.chroma_dir), Registry(settings.registry_path))


def _as_of(value: str | None, today: Callable[[], date]) -> date:
    if not value:
        return today()
    parsed = parse_date(value)
    if parsed is None:
        raise ValueError(f"Invalid date {value!r}, expected YYYY-MM-DD")
    return parsed


def build_tools(
    services: Services, today: Callable[[], date] = date.today
) -> tuple[list[BaseTool], list[BaseTool]]:
    """Return (read_tools, write_tools) bound to the given services."""

    # Tools return dicts, never bare lists: LangChain would turn an empty list
    # into an empty message content, which the OpenAI API rejects.

    @tool
    def list_contracts(name_contains: str | None = None) -> dict:
        """List the contracts of the corpus with their id and document name.

        Optionally keep only names containing `name_contains` (case-insensitive),
        e.g. "distributor". `validated` tells whether a human-validated record
        exists in the registry for that contract.
        """
        validated = {r.contract_id for r in services.registry.all_records()}
        rows = []
        for info in load_manifest().values():
            label = f"{info.document_name} {info.title}".lower()
            if name_contains and name_contains.lower() not in label:
                continue
            rows.append(
                {
                    "contract_id": info.contract_id,
                    "document_name": info.document_name,
                    "source_file": info.title,
                    "validated": info.contract_id in validated,
                }
            )
        return {"count": len(rows), "contracts": rows}

    @tool
    def search_clauses(query: str, contract_id: str | None = None, k: int = 5) -> dict:
        """Semantic search for clauses in the contracts (vector database).

        Use it to find and quote the text of clauses, e.g. "governing law" or
        "termination without cause". Restrict to one contract with `contract_id`.
        Returns passages with their contract id, character offsets and a
        similarity score (higher is closer). Quote these passages in answers.
        """
        if contract_id and contract_id not in load_manifest():
            raise KeyError(f"Unknown contract_id {contract_id!r}. Use list_contracts.")
        k = max(1, min(k, 10))
        hits = services.index.search(query, contract_id, k)
        return {"passages": [h.to_dict(max_chars=900) for h in hits]}

    @tool
    def extract_contract_fields(contract_id: str) -> dict:
        """Extract the standard fields of one contract (parties, dates, term,
        renewal, notice period, governing law, key clauses).

        Returns a PROPOSAL only: nothing is saved. Fields listed in `to_verify`
        could not be confirmed and must be checked by a human. To store the
        proposal, call save_contract_record with this exact record.
        """
        result = extract_contract(contract_id, services.index, services.extraction_model)
        return {
            "record": result.record.model_dump(mode="json"),
            "context_chars": result.context_chars,
            "used_full_text": result.used_full_text,
            "saved": False,
        }

    @tool
    def get_contract_status(contract_id: str, as_of: str | None = None) -> dict:
        """Deterministic status of one VALIDATED contract on a given day.

        Computed by Python from the registry: current term end (after automatic
        renewals), last day to send a non-renewal notice, days left. `as_of` is
        YYYY-MM-DD and defaults to today. Use this instead of computing dates.
        """
        record = services.registry.get_record(contract_id)
        if record is None:
            return {
                "error": f"{contract_id} has no validated record in the registry. "
                "Extract it and have it validated first."
            }
        status = compute_status(record, _as_of(as_of, today)).to_dict()
        status["contract_id"] = contract_id
        status["fields_to_verify"] = record.to_verify
        return status

    @tool
    def query_registry(
        governing_law: str | None = None,
        auto_renewal: bool | None = None,
        status: str | None = None,
        notice_deadline_within_days: int | None = None,
        has_clause: str | None = None,
        as_of: str | None = None,
    ) -> dict:
        """Filter and COUNT the validated contracts of the registry.

        All filters are optional and combined with AND:
        - governing_law: substring, e.g. "New York";
        - auto_renewal: true/false;
        - status: "active", "expired", "not_started", "perpetual" or "unknown"
          (on `as_of`);
        - notice_deadline_within_days: non-renewal notice due within N days;
        - has_clause: "exclusivity", "non_compete", "cap_on_liability",
          "termination_for_convenience", "minimum_commitment", "auto_renewal"
          or "perpetual".
        `as_of` is YYYY-MM-DD (default today). The `count` is exact: always use
        this tool for counts and lists, never count yourself.
        """
        return services.registry.query(
            as_of=_as_of(as_of, today),
            governing_law=governing_law,
            auto_renewal=auto_renewal,
            status=status,
            notice_deadline_within_days=notice_deadline_within_days,
            has_clause=has_clause,
        )

    @tool
    def save_contract_record(record: ContractRecord) -> str:
        """Save one contract record to the registry (a write).

        The application pauses and shows the record to a human reviewer, who can
        approve, edit or reject it. Pass the record exactly as returned by
        extract_contract_fields. One contract per call.
        """
        # Never executed: graph.py routes this call to the human_review node.
        raise RuntimeError("save_contract_record must go through human review")

    read_tools = [
        list_contracts,
        search_clauses,
        extract_contract_fields,
        get_contract_status,
        query_registry,
    ]
    return read_tools, [save_contract_record]
