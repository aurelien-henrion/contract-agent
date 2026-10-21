"""Tests for the deterministic date logic (durations, term ends, renewals, notices)."""

from datetime import date

import pytest

from contract_agent.calculations import (
    Duration,
    compute_status,
    initial_term_end,
    parse_date,
    parse_duration,
)
from contract_agent.schema import ContractRecord

AS_OF = date(2026, 10, 20)


# --- parse_duration -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("90 days", Duration(90, "days")),
        ("successive 1 year", Duration(1, "years")),
        ("sixty (60) days", Duration(60, "days")),
        ("2 weeks", Duration(14, "days")),  # weeks are converted to days
        ("12 Months", Duration(12, "months")),
        ("5 year", Duration(5, "years")),  # singular/plural both accepted
    ],
)
def test_parse_duration_variants(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["perpetual", "", None, "until the project is finished"])
def test_parse_duration_without_number_and_unit_returns_none(text):
    assert parse_duration(text) is None


def test_duration_str_and_approx_days():
    assert str(Duration(1, "years")) == "1 year"
    assert str(Duration(90, "days")) == "90 days"
    # Only used to compare durations: 12 months is about one year.
    assert Duration(12, "months").approx_days() == Duration(1, "years").approx_days() == 365
    assert Duration(1, "years").approx_days() == 365


# --- parse_date -------------------------------------------------------------------


def test_parse_date_iso_and_common_formats():
    assert parse_date("2020-03-05") == date(2020, 3, 5)
    assert parse_date(" 2020-03-05 ") == date(2020, 3, 5)
    assert parse_date("March 5, 2020") == date(2020, 3, 5)


@pytest.mark.parametrize("text", ["garbage", "", None, "2020-02-30"])
def test_parse_date_invalid_returns_none(text):
    assert parse_date(text) is None


@pytest.mark.parametrize("text", ["March 2020", "2020"])
def test_parse_date_refuses_partial_dates(text):
    # A missing day must not be filled in silently (it used to be today's day).
    assert parse_date(text) is None


# --- initial_term_end ---------------------------------------------------------------


def test_initial_term_end_prefers_explicit_expiration_date():
    record = ContractRecord(
        contract_id="X",
        effective_date=date(2020, 1, 1),
        initial_term="10 years",
        expiration_date=date(2022, 6, 30),
    )
    assert initial_term_end(record) == date(2022, 6, 30)


def test_initial_term_end_from_start_plus_term():
    record = ContractRecord(
        contract_id="X", effective_date=date(2020, 3, 1), initial_term="5 years"
    )
    assert initial_term_end(record) == date(2025, 3, 1)


def test_initial_term_end_falls_back_to_agreement_date():
    record = ContractRecord(
        contract_id="X", agreement_date=date(2020, 3, 1), initial_term="90 days"
    )
    assert initial_term_end(record) == date(2020, 5, 30)


def test_initial_term_end_perpetual_is_none():
    record = ContractRecord(contract_id="X", perpetual=True, expiration_date=date(2022, 1, 1))
    assert initial_term_end(record) is None


def test_initial_term_end_missing_data_is_none():
    assert initial_term_end(ContractRecord(contract_id="X")) is None
    # A start date without a term length is not enough.
    assert (
        initial_term_end(ContractRecord(contract_id="X", effective_date=date(2020, 1, 1))) is None
    )


def test_initial_term_end_month_end_edge():
    # January 31 + 1 month is the last day of February, not March 3.
    leap = ContractRecord(contract_id="X", effective_date=date(2020, 1, 31), initial_term="1 month")
    normal = ContractRecord(
        contract_id="X", effective_date=date(2021, 1, 31), initial_term="1 month"
    )
    assert initial_term_end(leap) == date(2020, 2, 29)
    assert initial_term_end(normal) == date(2021, 2, 28)


# --- compute_status -------------------------------------------------------------------


def test_status_active_during_initial_term():
    record = ContractRecord(
        contract_id="X", effective_date=date(2025, 1, 1), initial_term="3 years"
    )
    status = compute_status(record, AS_OF)
    assert status.status == "active"
    assert status.current_term_end == date(2028, 1, 1)
    assert status.renewals_so_far == 0
    assert status.notice_deadline is None  # no auto-renewal, so no notice to send


def test_status_term_ending_today_is_still_active():
    record = ContractRecord(contract_id="X", expiration_date=AS_OF)
    assert compute_status(record, AS_OF).status == "active"


def test_status_expired_without_auto_renewal():
    record = ContractRecord(contract_id="X", expiration_date=date(2020, 1, 1))
    status = compute_status(record, AS_OF)
    assert status.status == "expired"
    assert status.current_term_end == date(2020, 1, 1)
    assert status.notice_deadline is None
    assert "does not auto-renew" in status.explanation


def test_status_auto_renewal_rolls_forward_and_counts_renewals():
    # Initial term 2020-01-01 -> 2021-01-01, then yearly renewals up to 2027-01-01.
    record = ContractRecord(
        contract_id="X",
        effective_date=date(2020, 1, 1),
        initial_term="1 year",
        auto_renewal=True,
        renewal_term="1 year",
    )
    status = compute_status(record, AS_OF)
    assert status.status == "active"
    assert status.current_term_end == date(2027, 1, 1)
    assert status.renewals_so_far == 6
    assert "6 automatic renewal(s) of 1 year" in status.explanation


def test_status_notice_deadline_and_days_left():
    record = ContractRecord(
        contract_id="X",
        expiration_date=date(2027, 3, 31),
        auto_renewal=True,
        renewal_term="1 year",
        notice_period_to_terminate_renewal="60 days",
    )
    status = compute_status(record, AS_OF)
    assert status.current_term_end == date(2027, 3, 31)
    assert status.notice_deadline == date(2027, 1, 30)
    assert status.days_until_notice_deadline == 102
    assert "must be sent by 2027-01-30" in status.explanation


def test_status_gives_the_next_useful_deadline_when_the_current_one_passed():
    # The renewal of 2027-01-01 can no longer be stopped (deadline 2026-10-03 passed),
    # so the useful deadline is the one that stops the renewal of 2028-01-01.
    record = ContractRecord(
        contract_id="X",
        effective_date=date(2020, 1, 1),
        initial_term="1 year",
        auto_renewal=True,
        renewal_term="1 year",
        notice_period_to_terminate_renewal="90 days",
    )
    status = compute_status(record, AS_OF)
    assert status.current_term_end == date(2027, 1, 1)
    assert status.notice_deadline == date(2027, 10, 3)
    assert status.days_until_notice_deadline == 348
    assert "renewal after 2028-01-01" in status.explanation


def test_status_deadline_passed_without_known_renewal_term():
    # Initial term still running, notice deadline passed, renewal length unknown.
    record = ContractRecord(
        contract_id="X",
        expiration_date=date(2026, 11, 1),
        auto_renewal=True,
        notice_period_to_terminate_renewal="60 days",
    )
    status = compute_status(record, AS_OF)
    assert status.notice_deadline == date(2026, 9, 2)
    assert status.days_until_notice_deadline == -48
    assert "already passed" in status.explanation


def test_status_not_started_yet():
    record = ContractRecord(contract_id="X", effective_date=date(2027, 1, 1), initial_term="1 year")
    assert compute_status(record, AS_OF).status == "not_started"


@pytest.mark.parametrize(
    "text", ["1.5 years", "0.5 year", "1,000 days", "2 1/2 years", "1 year and 6 months"]
)
def test_parse_duration_refuses_ambiguous_values(text):
    # Better to flag the field for a human than to compute dates from a misread value.
    assert parse_duration(text) is None


def test_status_perpetual():
    status = compute_status(ContractRecord(contract_id="X", perpetual=True), AS_OF)
    assert status.status == "perpetual"
    assert status.current_term_end is None


def test_status_unknown_when_dates_are_missing():
    status = compute_status(ContractRecord(contract_id="X", initial_term="2 years"), AS_OF)
    assert status.status == "unknown"
    assert status.current_term_end is None


def test_status_to_dict_is_json_friendly():
    record = ContractRecord(contract_id="X", expiration_date=date(2027, 1, 1))
    data = compute_status(record, AS_OF).to_dict()
    assert data["as_of"] == "2026-10-20"
    assert data["current_term_end"] == "2027-01-01"
    assert data["notice_deadline"] is None


def test_status_monthly_renewals_do_not_drift_after_february():
    # Renewal N is computed from the initial end, not added one month at a time:
    # Jan 31 + 3 months is Apr 30, not Apr 28 (Jan 31 -> Feb 28 -> Mar 28 -> Apr 28).
    record = ContractRecord(
        contract_id="C001",
        expiration_date=date(2026, 1, 31),
        auto_renewal=True,
        renewal_term="1 month",
    )
    status = compute_status(record, date(2026, 4, 15))
    assert status.current_term_end == date(2026, 4, 30)
    assert status.renewals_so_far == 3


def test_status_auto_renewal_without_renewal_term_is_unknown():
    # The contract renews but we do not know for how long: do not claim it expired.
    record = ContractRecord(contract_id="C001", expiration_date=date(2020, 1, 1), auto_renewal=True)
    status = compute_status(record, AS_OF)
    assert status.status == "unknown"
    assert "renewal term is unknown" in status.explanation
