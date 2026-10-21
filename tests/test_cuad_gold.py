"""Tests for the CUAD gold label parsing (dates, booleans, parties, records)."""

from datetime import date

import pytest

from contract_agent.corpus import load_contract_text
from contract_agent.cuad_gold import (
    NOT_AUTOMATIC_RENEWAL,
    GoldDate,
    gold_auto_renewal,
    gold_to_record,
    is_perpetual,
    load_gold,
    parse_gold_bool,
    parse_gold_date,
    parse_gold_parties,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1/13/05", GoldDate(2005, date(2005, 1, 13))),  # two-digit year <= 30 -> 20xx
        ("3/11/98", GoldDate(1998, date(1998, 3, 11))),  # two-digit year > 30 -> 19xx
        ("1/15/28", GoldDate(2028, date(2028, 1, 15))),  # real C004 expiration date
        ("12/31/2004", GoldDate(2004, date(2004, 12, 31))),
        ("[]/[]/2020", GoldDate(2020, None)),  # only the year is known
        ("07/[]/2013", GoldDate(2013, None)),
        ("2/30/20", GoldDate(2020, None)),  # impossible day: keep the year only
    ],
)
def test_parse_gold_date(text, expected):
    assert parse_gold_date(text) == expected


@pytest.mark.parametrize("text", ["", "[]/[]/[]", "[]/[]/19[]", "Perpetual", "January 2005"])
def test_parse_gold_date_invalid_returns_none(text):
    assert parse_gold_date(text) is None


def test_parse_gold_bool_and_perpetual():
    assert parse_gold_bool("Yes") is True
    assert parse_gold_bool(" yes ") is True
    assert parse_gold_bool("No") is False
    assert parse_gold_bool("") is False
    assert is_perpetual("Perpetual") is True
    assert is_perpetual("perpetual ") is True
    assert is_perpetual("1/1/20") is False


def test_parse_gold_parties_drops_aliases():
    text = 'TOM WATSON ("CONSULTANT"); ADAMS GOLF, LTD. ("ADAMS GOLF")'
    assert parse_gold_parties(text) == ["TOM WATSON", "ADAMS GOLF, LTD"]


def test_parse_gold_parties_curly_quotes_and_empty_parts():
    text = "Acme Corp. (“Acme”); Beta LLC (“Beta”); (the “Parties”)"
    assert parse_gold_parties(text) == ["Acme Corp", "Beta LLC"]
    assert parse_gold_parties("") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A name stops at its alias, even when text follows the alias.
        ('Acme Ltd ("Acme"), solely for purposes of Section 1', ["Acme Ltd"]),
        ('Acme Ltd "Acme"; Beta Inc. "Sponsor"', ["Acme Ltd", "Beta Inc"]),
        # An alias that is never closed is not a party.
        ('Acme Ltd ("Acme"); (hereinafter the "Parties", and each a "party"', ["Acme Ltd"]),
        # ';' inside square brackets does not separate parties.
        (
            'Acme Ltd ("A"); Beta Inc ("B"), for Section 1[Confidentiality; Non-compete]',
            ["Acme Ltd", "Beta Inc"],
        ),
        # 'A and B' made only of earlier aliases is the group, not a third party...
        (
            'Acme Ltd ("Company"); Beta Inc ("Consultant"); Company and Consultant (the "Parties")',
            ["Acme Ltd", "Beta Inc"],
        ),
        # ...but a real name containing 'and' is kept.
        ('Johnson and Johnson ("J&J"); Beta Inc ("Beta")', ["Johnson and Johnson", "Beta Inc"]),
        # Parentheses inside a name are kept; redacted names are skipped.
        ('Rise (Tianjin) Co., Ltd. ("Provider"); [*] ("Recipient")', ["Rise (Tianjin) Co., Ltd"]),
    ],
)
def test_parse_gold_parties_rules(text, expected):
    assert parse_gold_parties(text) == expected


def test_parse_gold_parties_on_the_hard_cuad_answers():
    # Checked by hand against the raw CUAD strings (alias text used to become parties).
    gold = load_gold()
    expected = {
        "C017": ["Driven Deliveries, Inc", "TruckThat LLC"],
        "C018": ["drkoop.com, inc", "Vitamin Shoppe Industries, Inc"],
        "C026": ["THE HERTZ CORPORATION", "HERTZ SYSTEM, INC", "HERC RENTALS INC"],
        "C027": ["HPIL ENERGYTECH Inc", "GINARES GROUP AG"],
        "C028": ["DGT Corp", "Dolphin Industries Limited"],
        "C036": ["Loop Industries, Inc", "Indorama Loop Technologies, LLC"],
        "C038": ["Gunston Consulting, LLC", "Medalist Diversified REIT, Inc"],
        "C048": [
            "Quaker Chemical Corporation",
            "Gulf Houghton Lubricants Ltd",
            "Gulf Oil International Limited",
            "GOCL Corporation Limited",
            "Gulf Oil Lubricants India, Ltd",
        ],
    }
    for contract_id, names in expected.items():
        assert parse_gold_parties(gold[contract_id]["answers"]["parties"]) == names, contract_id


def test_gold_auto_renewal():
    assert gold_auto_renewal("C004", "successive 10 years") is True
    assert gold_auto_renewal("C020", "perpetual") is False
    assert gold_auto_renewal("C001", "") is False
    # Hand-checked: these renewals need a party's decision.
    assert NOT_AUTOMATIC_RENEWAL == {"C041", "C059"}
    gold = load_gold()
    for contract_id in NOT_AUTOMATIC_RENEWAL:
        renewal_term = gold[contract_id]["answers"]["renewal_term"]
        assert renewal_term  # CUAD does give a renewal term...
        assert gold_auto_renewal(contract_id, renewal_term) is False  # ...but not automatic
        assert gold_to_record(gold[contract_id]).auto_renewal is False


def test_load_gold_has_one_item_per_contract():
    gold = load_gold()
    assert len(gold) == 60
    assert set(gold) == {f"C{i:03d}" for i in range(1, 61)}


def test_gold_spans_point_into_the_contract_text():
    # CUAD gives character offsets of the clauses: they must match our text files.
    item = load_gold()["C001"]
    start, end = item["spans"]["Governing Law"][0]
    assert "State of Kansas" in load_contract_text("C001")[start:end]


def test_gold_to_record_c001_unknown_expiration():
    record = gold_to_record(load_gold()["C001"])
    assert record.contract_id == "C001"
    assert record.document_name == "ENDORSEMENT AGREEMENT"
    assert record.parties == ["TOM WATSON", "ADAMS GOLF, LTD"]
    assert record.agreement_date == date(2005, 1, 13)
    assert record.effective_date == date(2004, 9, 1)
    # Gold expiration is "[]/[]/[]": unknown, so it must be flagged, not guessed.
    assert record.expiration_date is None
    assert record.to_verify == ["expiration_date"]
    assert record.governing_law == "Kansas"
    assert record.auto_renewal is False
    assert (record.exclusivity, record.non_compete, record.minimum_commitment) == (True, True, True)
    assert (record.cap_on_liability, record.termination_for_convenience) == (False, False)


def test_gold_to_record_c003_perpetual_with_renewal():
    record = gold_to_record(load_gold()["C003"])
    assert record.perpetual is True
    assert record.expiration_date is None
    assert record.auto_renewal is True
    assert record.renewal_term == "1 year"
    assert record.notice_period_to_terminate_renewal == "120 days"
    assert record.governing_law == "Nevada"
    # The third CUAD "party" is only an alias in parentheses: it is dropped.
    assert record.parties == [
        "Mutual Insurance Corporation of America",
        "Stratton, Cheeseman & Walsh-Nevada, Inc",
    ]
    assert record.to_verify == []  # "Perpetual" is not an unparsable date


def test_gold_to_record_c004_dates_and_renewal():
    record = gold_to_record(load_gold()["C004"])
    assert record.document_name == "ODM SUPPLY AGREEMENT"
    assert record.agreement_date == date(2018, 1, 15)
    assert record.expiration_date == date(2028, 1, 15)
    assert record.auto_renewal is True
    assert record.renewal_term == "10 years"  # from "successive 10 years"
    assert record.notice_period_to_terminate_renewal == "6 months"
    assert record.governing_law == "England"
    assert record.to_verify == []


def test_gold_to_record_c007_partial_dates_go_to_verify():
    record = gold_to_record(load_gold()["C007"])
    assert record.agreement_date is None
    assert record.effective_date is None
    assert record.expiration_date is None
    assert record.to_verify == ["agreement_date", "effective_date", "expiration_date"]
    assert record.renewal_term == "1 year"
