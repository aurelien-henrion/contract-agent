"""Tests for the agent's tools, called directly (without the graph)."""

from datetime import date

import pytest
from conftest import TODAY

from contract_agent import tools as tools_module
from contract_agent.extraction import ExtractionResult
from contract_agent.schema import ContractRecord
from contract_agent.tools import WRITE_TOOL_NAMES, build_tools


@pytest.fixture
def tools(services) -> dict:
    """All tools by name, with "today" fixed to 2026-10-20."""
    read_tools, write_tools = build_tools(services, today=lambda: TODAY)
    return {t.name: t for t in read_tools + write_tools}


def test_tool_lists(services):
    read_tools, write_tools = build_tools(services)
    assert {t.name for t in write_tools} == WRITE_TOOL_NAMES == {"save_contract_record"}
    assert WRITE_TOOL_NAMES.isdisjoint(t.name for t in read_tools)


def test_list_contracts_and_validated_flag(tools, services):
    result = tools["list_contracts"].invoke({})
    assert result["count"] == len(result["contracts"])
    rows = result["contracts"]
    assert len(rows) == 60
    assert not any(row["validated"] for row in rows)

    services.registry.save_record(ContractRecord(contract_id="C001"), validated_by="alice")
    rows = {row["contract_id"]: row for row in tools["list_contracts"].invoke({})["contracts"]}
    assert rows["C001"]["validated"] is True
    assert rows["C002"]["validated"] is False


def test_list_contracts_name_filter_is_case_insensitive(tools):
    rows = tools["list_contracts"].invoke({"name_contains": "ENDORSEMENT"})["contracts"]
    assert "C001" in {row["contract_id"] for row in rows}
    for row in rows:
        assert "endorsement" in f"{row['document_name']} {row['source_file']}".lower()


def test_search_clauses_unknown_contract_id_raises(tools):
    # The graph's ToolNode turns this KeyError into an error message for the model.
    with pytest.raises(KeyError, match="C999"):
        tools["search_clauses"].invoke({"query": "governing law", "contract_id": "C999"})


def test_search_clauses_returns_short_passages_and_caps_k(tools, services):
    sentence = "This agreement is governed by the laws of the State of Kansas. "
    services.index.index_contract("C001", sentence * 400)  # about 25 chunks

    hits = tools["search_clauses"].invoke(
        {"query": "governing law", "contract_id": "C001", "k": 100}
    )
    hits = hits["passages"]
    assert len(hits) == 10  # k is capped at 10
    for hit in hits:
        assert hit["contract_id"] == "C001"
        assert len(hit["text"]) <= 900 + len("...")


def test_get_contract_status_for_unvalidated_contract_returns_error(tools):
    result = tools["get_contract_status"].invoke({"contract_id": "C001"})
    assert set(result) == {"error"}
    assert "no validated record" in result["error"]


def test_get_contract_status_for_validated_contract(tools, services):
    record = ContractRecord(
        contract_id="C001", expiration_date=date(2027, 1, 1), to_verify=["governing_law"]
    )
    services.registry.save_record(record, validated_by="alice")

    result = tools["get_contract_status"].invoke({"contract_id": "C001"})
    assert result["as_of"] == "2026-10-20"  # defaults to the injected "today"
    assert result["status"] == "active"
    assert result["contract_id"] == "C001"
    assert result["fields_to_verify"] == ["governing_law"]

    later = tools["get_contract_status"].invoke({"contract_id": "C001", "as_of": "2027-06-01"})
    assert later["status"] == "expired"


def test_get_contract_status_invalid_as_of_raises(tools, services):
    services.registry.save_record(ContractRecord(contract_id="C001"), validated_by="alice")
    with pytest.raises(ValueError, match="Invalid date"):
        tools["get_contract_status"].invoke({"contract_id": "C001", "as_of": "tomorrow"})


def test_query_registry_passes_filters_through(tools, services, monkeypatch):
    calls = []

    def fake_query(**kwargs):
        calls.append(kwargs)
        return {"as_of": "x", "count": 0, "contracts": []}

    monkeypatch.setattr(services.registry, "query", fake_query)
    tools["query_registry"].invoke(
        {
            "governing_law": "New York",
            "auto_renewal": True,
            "status": "active",
            "notice_deadline_within_days": 30,
            "has_clause": "exclusivity",
            "as_of": "2027-01-15",
        }
    )
    assert calls == [
        {
            "as_of": date(2027, 1, 15),
            "governing_law": "New York",
            "auto_renewal": True,
            "status": "active",
            "notice_deadline_within_days": 30,
            "has_clause": "exclusivity",
        }
    ]


def test_query_registry_counts_real_records(tools, services):
    services.registry.save_record(
        ContractRecord(contract_id="C001", governing_law="New York", exclusivity=True), "alice"
    )
    services.registry.save_record(
        ContractRecord(contract_id="C002", governing_law="Texas"), "alice"
    )

    result = tools["query_registry"].invoke({"governing_law": "new york"})
    assert result["as_of"] == "2026-10-20"
    assert result["count"] == 1
    assert result["contracts"][0]["contract_id"] == "C001"
    assert tools["query_registry"].invoke({"has_clause": "exclusivity"})["count"] == 1
    with pytest.raises(ValueError):
        tools["query_registry"].invoke({"has_clause": "unknown_clause"})


def test_extract_contract_fields_returns_a_proposal_and_saves_nothing(tools, services, monkeypatch):
    def fake_extract(contract_id, index, model):
        record = ContractRecord(contract_id=contract_id, governing_law="Kansas")
        return ExtractionResult(record, context_chars=1234, used_full_text=False)

    monkeypatch.setattr(tools_module, "extract_contract", fake_extract)
    result = tools["extract_contract_fields"].invoke({"contract_id": "C001"})

    assert result["saved"] is False
    assert result["record"]["governing_law"] == "Kansas"
    assert result["context_chars"] == 1234
    assert services.registry.all_records() == []


def test_save_tool_body_never_writes(tools, services):
    # Its body only raises: the real write is done by the graph after human review.
    with pytest.raises(RuntimeError, match="human review"):
        tools["save_contract_record"].invoke({"record": {"contract_id": "C001"}})
    assert services.registry.all_records() == []


def test_tools_return_dicts_even_when_nothing_matches(tools):
    # An empty list would become an empty message content, rejected by the OpenAI API.
    result = tools["list_contracts"].invoke({"name_contains": "no-such-contract"})
    assert result == {"count": 0, "contracts": []}
