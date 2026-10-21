"""Tests for the SQLite registry: writes, audit log and deterministic queries."""

import json
from datetime import date

import pytest
from conftest import TODAY

from contract_agent.schema import ContractRecord


def test_save_and_get_record(registry):
    record = ContractRecord(contract_id="C001", governing_law="Kansas", parties=["A", "B"])
    registry.save_record(record, validated_by="alice")
    assert registry.get_record("C001") == record
    assert registry.get_record("C002") is None


def test_save_replaces_existing_record(registry):
    registry.save_record(ContractRecord(contract_id="C001", governing_law="Kansas"), "alice")
    registry.save_record(ContractRecord(contract_id="C001", governing_law="Texas"), "bob")
    assert registry.get_record("C001").governing_law == "Texas"
    assert len(registry.all_records()) == 1


def test_audit_log_records_saves_and_rejections(registry):
    registry.save_record(ContractRecord(contract_id="C001"), "alice", details={"action": "approve"})
    registry.log_event("bob", "reject_proposal", "C002", {"comment": "wrong dates"})

    log = registry.audit_log()
    assert len(log) == 2
    # Most recent first.
    assert (log[0]["actor"], log[0]["action"], log[0]["contract_id"]) == (
        "bob",
        "reject_proposal",
        "C002",
    )
    assert json.loads(log[0]["details"]) == {"comment": "wrong dates"}
    assert (log[1]["actor"], log[1]["action"], log[1]["contract_id"]) == (
        "alice",
        "save_record",
        "C001",
    )
    assert json.loads(log[1]["details"]) == {"action": "approve"}
    # A rejection is logged but writes no contract.
    assert registry.get_record("C002") is None
    assert len(registry.audit_log(limit=1)) == 1


@pytest.fixture
def filled_registry(registry):
    """Six contracts covering every status and filter, on TODAY = 2026-10-20."""
    records = [
        # Active, auto-renews, notice due 2026-11-01 (in 12 days).
        ContractRecord(
            contract_id="C001",
            governing_law="New York",
            expiration_date=date(2026, 12, 1),
            auto_renewal=True,
            renewal_term="1 year",
            notice_period_to_terminate_renewal="30 days",
            non_compete=True,
        ),
        # Expired.
        ContractRecord(
            contract_id="C002",
            governing_law="State of New York",
            expiration_date=date(2020, 1, 1),
            exclusivity=True,
        ),
        # Perpetual.
        ContractRecord(contract_id="C003", governing_law="Delaware", perpetual=True),
        # Unknown: no dates at all.
        ContractRecord(contract_id="C004"),
        # Active, auto-renews, notice due 2027-04-01 (in 163 days).
        ContractRecord(
            contract_id="C005",
            governing_law="Delaware",
            expiration_date=date(2027, 6, 30),
            auto_renewal=True,
            renewal_term="1 year",
            notice_period_to_terminate_renewal="90 days",
        ),
        # Active, auto-renews, but the notice deadline (2026-09-02) has passed.
        ContractRecord(
            contract_id="C006",
            governing_law="Texas",
            expiration_date=date(2026, 11, 1),
            auto_renewal=True,
            renewal_term="1 year",
            notice_period_to_terminate_renewal="60 days",
        ),
    ]
    for record in records:
        registry.save_record(record, validated_by="test")
    return registry


def ids(result: dict) -> list[str]:
    """Contract ids of a query result, after checking that `count` is exact."""
    assert result["count"] == len(result["contracts"])
    return [row["contract_id"] for row in result["contracts"]]


def test_query_without_filters_returns_everything(filled_registry):
    result = filled_registry.query(as_of=TODAY)
    assert result["as_of"] == "2026-10-20"
    assert result["count"] == 6
    assert ids(result) == ["C001", "C002", "C003", "C004", "C005", "C006"]


def test_query_governing_law_substring_is_case_insensitive(filled_registry):
    assert ids(filled_registry.query(as_of=TODAY, governing_law="york")) == ["C001", "C002"]
    assert ids(filled_registry.query(as_of=TODAY, governing_law="California")) == []


def test_query_auto_renewal(filled_registry):
    assert ids(filled_registry.query(as_of=TODAY, auto_renewal=True)) == ["C001", "C005", "C006"]
    assert ids(filled_registry.query(as_of=TODAY, auto_renewal=False)) == ["C002", "C003", "C004"]


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("active", ["C001", "C005", "C006"]),
        ("expired", ["C002"]),
        ("perpetual", ["C003"]),
        ("unknown", ["C004"]),
    ],
)
def test_query_status(filled_registry, status, expected):
    assert ids(filled_registry.query(as_of=TODAY, status=status)) == expected


def test_query_notice_deadline_within_days(filled_registry):
    within_30 = filled_registry.query(as_of=TODAY, notice_deadline_within_days=30)
    assert ids(within_30) == ["C001"]
    assert within_30["contracts"][0]["notice_deadline"] == "2026-11-01"
    # C006's deadline for the coming renewal has passed (2026-09-02): the useful one
    # is for the next term (2027-09-02, in 317 days).
    assert ids(filled_registry.query(as_of=TODAY, notice_deadline_within_days=365)) == [
        "C001",
        "C005",
        "C006",
    ]


def test_query_has_clause(filled_registry):
    assert ids(filled_registry.query(as_of=TODAY, has_clause="non_compete")) == ["C001"]
    assert ids(filled_registry.query(as_of=TODAY, has_clause="exclusivity")) == ["C002"]
    assert ids(filled_registry.query(as_of=TODAY, has_clause="perpetual")) == ["C003"]


def test_query_invalid_has_clause_raises(filled_registry):
    with pytest.raises(ValueError):
        filled_registry.query(as_of=TODAY, has_clause="governing_law")


def test_query_filters_are_combined_with_and(filled_registry):
    result = filled_registry.query(as_of=TODAY, governing_law="Delaware", status="active")
    assert ids(result) == ["C005"]
    row = result["contracts"][0]
    assert row["current_term_end"] == "2027-06-30"
    assert row["notice_deadline"] == "2027-04-01"


def test_query_depends_on_as_of(filled_registry):
    # On 2019-06-01 the contract C002 had not expired yet.
    assert "C002" in ids(filled_registry.query(as_of=date(2019, 6, 1), status="active"))


def test_validations_gives_who_validated_each_record(registry):
    registry.save_record(ContractRecord(contract_id="C001"), validated_by="alice")
    validations = registry.validations()
    assert validations["C001"]["validated_by"] == "alice"
    assert validations["C001"]["validated_at"]  # ISO timestamp


def test_query_refuses_an_unknown_status(filled_registry):
    assert filled_registry.query(as_of=TODAY, status="Active")["count"] == 3  # case ignored
    with pytest.raises(ValueError, match="status must be one of"):
        filled_registry.query(as_of=TODAY, status="terminated")


def test_registry_is_safe_with_several_threads(filled_registry):
    # Streamlit sessions and parallel tool calls share one Registry object.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(lambda _: filled_registry.query(as_of=TODAY)["count"], range(200)))
    assert set(counts) == {6}
