"""Tests for the extraction pipeline: Python validation of the LLM proposal,
context building, and the end-to-end extraction with a scripted model."""

import re
from datetime import date

from fakes import ScriptedChatModel, tool_call
from langchain_core.messages import AIMessage

from contract_agent.corpus import load_contract_text
from contract_agent.extraction import (
    MAX_CONTEXT_CHARS,
    PREAMBLE_CHARS,
    build_context,
    extract_contract,
    validate_extraction,
)
from contract_agent.schema import Evidence, ExtractedFields

CONTRACT = """SUPPLY AGREEMENT

This Supply Agreement is entered into as of March 5, 2020 by and between
Acme Corp. and Beta LLC.

The initial term of this Agreement is five (5) years from the Effective Date.

This Agreement shall automatically renew for successive one (1) year periods unless either
party gives ninety (90) days written notice of non-renewal.

This Agreement shall be governed by the laws of the State of New York.
"""

DATE_QUOTE = "This Supply Agreement is entered into as of March 5, 2020"
TERM_QUOTE = "The initial term of this Agreement is five (5) years"
RENEWAL_QUOTE = (
    "This Agreement shall automatically renew for successive one (1) year periods unless either "
    "party gives ninety (90) days written notice of non-renewal."
)
LAW_QUOTE = "This Agreement shall be governed by the laws of the State of New York."


def make_fields(**overrides) -> ExtractedFields:
    """An LLM proposal with every field empty; override what the test needs."""
    values = {
        "document_name": None,
        "parties": ["Acme Corp.", "Beta LLC"],
        "agreement_date": None,
        "effective_date": None,
        "expiration_date": None,
        "initial_term": None,
        "perpetual": False,
        "auto_renewal": False,
        "renewal_term": None,
        "notice_period_to_terminate_renewal": None,
        "governing_law": None,
        "termination_for_convenience": False,
        "exclusivity": False,
        "non_compete": False,
        "cap_on_liability": False,
        "minimum_commitment": False,
        "evidence": [],
        "uncertain_fields": [],
    }
    values.update(overrides)
    return ExtractedFields(**values)


def evidence(field: str, quote: str) -> Evidence:
    return Evidence(field=field, quote=quote)


# --- validate_extraction: a fully grounded proposal ---------------------------------


def test_fully_grounded_extraction_has_nothing_to_verify():
    raw = make_fields(
        document_name="SUPPLY AGREEMENT",
        agreement_date="2020-03-05",
        initial_term="five (5) years",
        auto_renewal=True,
        renewal_term="one (1) year",
        notice_period_to_terminate_renewal="90 days",
        governing_law="New York",
        evidence=[
            evidence("agreement_date", DATE_QUOTE),
            evidence("initial_term", TERM_QUOTE),
            evidence("auto_renewal", RENEWAL_QUOTE),
            evidence("renewal_term", RENEWAL_QUOTE),
            evidence("notice_period_to_terminate_renewal", RENEWAL_QUOTE),
            evidence("governing_law", LAW_QUOTE),
        ],
    )
    record = validate_extraction(raw, "C001", CONTRACT)
    assert record.contract_id == "C001"
    assert record.agreement_date == date(2020, 3, 5)
    assert record.initial_term == "5 years"  # normalised by Python
    assert record.notice_period_to_terminate_renewal == "90 days"
    assert len(record.evidence) == 6
    # "one (1) year" has a digit followed by ")" and a unit: it is parsed too.
    assert record.renewal_term == "1 year"
    assert record.to_verify == []


# --- grounding -----------------------------------------------------------------------


def test_quote_found_in_text_is_kept():
    raw = make_fields(governing_law="New York", evidence=[evidence("governing_law", LAW_QUOTE)])
    record = validate_extraction(raw, "C001", CONTRACT)
    assert [e.field for e in record.evidence] == ["governing_law"]
    assert "governing_law" not in record.to_verify


def test_paraphrased_quote_is_dropped_and_flagged():
    raw = make_fields(
        governing_law="New York",
        evidence=[evidence("governing_law", "The contract is subject to New York law.")],
    )
    record = validate_extraction(raw, "C001", CONTRACT)
    assert record.evidence == []
    assert "governing_law" in record.to_verify


def test_value_without_any_quote_is_flagged():
    record = validate_extraction(make_fields(governing_law="New York"), "C001", CONTRACT)
    assert record.to_verify == ["governing_law"]


def test_whitespace_case_and_quote_marks_are_tolerated():
    # The source sentence spans two lines; the quote is on one line, in another case,
    # wrapped in typographic quotes.
    quote = "“this supply agreement is ENTERED INTO as of march 5, 2020 by and between acme”"
    raw = make_fields(agreement_date="2020-03-05", evidence=[evidence("agreement_date", quote)])
    record = validate_extraction(raw, "C001", CONTRACT)
    assert len(record.evidence) == 1
    assert record.to_verify == []


def test_very_short_quote_is_not_accepted():
    raw = make_fields(governing_law="New York", evidence=[evidence("governing_law", "York")])
    assert "governing_law" in validate_extraction(raw, "C001", CONTRACT).to_verify


def test_true_boolean_without_evidence_is_flagged():
    record = validate_extraction(make_fields(exclusivity=True), "C001", CONTRACT)
    assert record.exclusivity is True  # the value is kept for the reviewer...
    assert "exclusivity" in record.to_verify  # ...but flagged
    # False booleans need no evidence.
    assert "non_compete" not in record.to_verify


# --- typed values ----------------------------------------------------------------------


def test_unparsable_date_is_flagged():
    raw = make_fields(
        agreement_date="sometime in spring", evidence=[evidence("agreement_date", DATE_QUOTE)]
    )
    record = validate_extraction(raw, "C001", CONTRACT)
    assert record.agreement_date is None
    assert "agreement_date" in record.to_verify


def test_unparsable_duration_is_flagged_and_kept_as_text():
    raw = make_fields(
        initial_term="until the project ends", evidence=[evidence("initial_term", TERM_QUOTE)]
    )
    record = validate_extraction(raw, "C001", CONTRACT)
    assert record.initial_term == "until the project ends"
    assert "initial_term" in record.to_verify


# --- consistency rules ---------------------------------------------------------------------


def test_auto_renewal_without_renewal_term():
    raw = make_fields(auto_renewal=True, evidence=[evidence("auto_renewal", RENEWAL_QUOTE)])
    assert validate_extraction(raw, "C001", CONTRACT).to_verify == ["renewal_term"]


def test_perpetual_with_expiration_date():
    # Both values have a (verified) quote, so only the consistency rule can flag them.
    raw = make_fields(
        perpetual=True,
        expiration_date="2030-01-01",
        evidence=[evidence("perpetual", TERM_QUOTE), evidence("expiration_date", TERM_QUOTE)],
    )
    assert validate_extraction(raw, "C001", CONTRACT).to_verify == ["perpetual"]


def test_expiration_before_start():
    raw = make_fields(
        agreement_date="2020-03-05",
        expiration_date="2019-01-01",
        evidence=[evidence("agreement_date", DATE_QUOTE), evidence("expiration_date", TERM_QUOTE)],
    )
    assert validate_extraction(raw, "C001", CONTRACT).to_verify == ["expiration_date"]


def test_no_parties():
    assert "parties" in validate_extraction(make_fields(parties=[]), "C001", CONTRACT).to_verify


def test_llm_uncertain_fields_are_kept_and_unknown_names_ignored():
    raw = make_fields(uncertain_fields=["governing_law", "not_a_field"])
    assert validate_extraction(raw, "C001", CONTRACT).to_verify == ["governing_law"]


# --- build_context ---------------------------------------------------------------------------


def test_short_text_is_sent_in_full(index):
    context, used_full_text = build_context("C001", CONTRACT, index)
    assert context == CONTRACT
    assert used_full_text is True


def test_long_text_gives_a_bounded_targeted_context(index):
    text = load_contract_text("C001")  # 24 632 characters
    index.index_contract("C001", text)
    context, used_full_text = build_context("C001", text, index)

    assert used_full_text is False
    assert context.startswith(f"[characters 0-{PREAMBLE_CHARS}]\n{text[:PREAMBLE_CHARS]}")
    # Every part is a real slice of the contract, announced by its offsets.
    headers = re.findall(r"\[characters (\d+)-(\d+)\]", context)
    assert len(headers) > 1
    for start, end in headers:
        assert text[int(start) : int(end)] in context
    # Only the small headers and separators may exceed the character budget.
    assert len(context) <= MAX_CONTEXT_CHARS + 40 * len(headers)


# --- extract_contract end-to-end --------------------------------------------------------------


def test_extract_contract_end_to_end_with_scripted_model(index):
    text = load_contract_text("C001")
    index.index_contract("C001", text)
    law_quote = "This Agreement shall be governed and construed according to the laws of the State of Kansas."
    proposal = make_fields(
        document_name="ENDORSEMENT AGREEMENT",
        parties=["TOM WATSON", "ADAMS GOLF, LTD."],
        agreement_date="2005-01-13",
        governing_law="Kansas",
        exclusivity=True,  # no quote given: must be flagged
        evidence=[
            evidence("agreement_date", "This Agreement is entered into on January 13, 2005"),
            evidence("governing_law", law_quote),
        ],
    )
    # The default structured output of LangChain asks for a tool call named after the
    # schema; the scripted model answers with exactly that.
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[tool_call("ExtractedFields", proposal.model_dump(), "call_1")],
            )
        ]
    )

    result = extract_contract("C001", index, model=model)

    assert result.used_full_text is False
    record = result.record
    assert record.contract_id == "C001"
    assert record.governing_law == "Kansas"
    assert record.agreement_date == date(2005, 1, 13)
    assert {e.field for e in record.evidence} == {"agreement_date", "governing_law"}
    assert record.to_verify == ["exclusivity"]
    # The model received the system prompt and the targeted context.
    system, human = model.seen[0]
    assert "meticulous contract analyst" in system.content
    assert human.content.startswith("Contract id: C001")
    assert result.context_chars == len(human.content.split("Contract text:\n\n", 1)[1])
