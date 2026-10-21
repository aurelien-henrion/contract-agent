"""Tests of the evaluation harness: scoring rules, question set, and the loops run with fakes."""

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest
from fakes import ScriptedChatModel, tool_call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from contract_agent import evaluation as ev
from contract_agent.calculations import compute_status
from contract_agent.config import get_settings
from contract_agent.corpus import load_contract_text
from contract_agent.cuad_gold import gold_to_record, load_gold
from contract_agent.schema import ContractRecord, Evidence, ExtractedFields
from contract_agent.tools import Services, build_tools
from contract_agent.usage import BudgetExceededError

# evaluation/run_eval.py is a script, not part of the package: load it from its path.
RUN_EVAL_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "run_eval.py"
_spec = importlib.util.spec_from_file_location("run_eval", RUN_EVAL_PATH)
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


@pytest.fixture
def eval_services(index):
    """The offline test index (conftest.py) with C001 indexed, and a registry seeded from gold."""
    index.index_contract("C001", load_contract_text("C001"))
    registry = run_eval.seeded_registry(load_gold())
    yield Services(index, registry)
    registry.close()


# --- Retrieval scoring ---------------------------------------------------------------


def test_score_retrieval_gives_rank_of_first_overlapping_chunk():
    hits = [(0, 100), (500, 950), (1000, 1500)]
    spans = [[950, 1100], [3100, 3200]]
    # (500, 950) only touches the span's first character position: [start, end) do not overlap.
    assert ev.score_retrieval(hits, spans, preamble_chars=3000) == {
        "rank": 3,
        "n_spans": 2,
        "n_spans_in_preamble": 1,
    }
    assert ev.score_retrieval([(0, 100)], spans, preamble_chars=3000)["rank"] is None


def test_retrieval_summary_computes_recall_at_k():
    rows = [
        {"category": "Governing Law", "rank": 1, "n_spans": 1, "n_spans_in_preamble": 0},
        {"category": "Governing Law", "rank": 4, "n_spans": 1, "n_spans_in_preamble": 0},
        {"category": "Parties", "rank": None, "n_spans": 2, "n_spans_in_preamble": 2},
    ]
    summary = ev.retrieval_summary(rows)
    assert list(summary["per_category"]) == ["Parties", "Governing Law"]  # CUAD order
    law = summary["per_category"]["Governing Law"]
    assert (law["recall@1"], law["recall@3"], law["recall@5"]) == (0.5, 0.5, 1.0)
    assert summary["overall"]["pairs"] == 3
    assert summary["overall"]["recall@5"] == 0.667
    assert summary["overall"]["spans_in_preamble"] == 0.5


# --- Extraction scoring --------------------------------------------------------------


def test_score_date_rules():
    assert ev.score_date(date(2005, 1, 13), "1/13/05") is True
    assert ev.score_date(date(2005, 1, 14), "1/13/05") is False
    assert ev.score_date(None, "1/13/05") is False
    # Empty gold: the contract has no such date, so we must not invent one.
    assert ev.score_date(None, "") is True
    assert ev.score_date(date(2020, 1, 1), "") is False
    # Partial or unparsable gold: the contract has no full date, so it is not scored
    # (the extraction returns None there, and inventing a day must not score either).
    assert ev.score_date(None, "[]/[]/2020") is None
    assert ev.score_date(date(2020, 1, 1), "[]/[]/2020") is None
    assert ev.score_date(None, "07/[]/2013") is None
    assert ev.score_date(date(2020, 1, 1), "[]/[]/[]") is None


def test_score_expiration_uses_the_python_computed_term_end():
    record = ContractRecord(
        contract_id="X", effective_date=date(2018, 1, 15), initial_term="10 years"
    )
    assert ev.score_expiration(record, "1/15/28") is True
    assert (
        ev.score_expiration(record.model_copy(update={"initial_term": "5 years"}), "1/15/28")
        is False
    )
    assert ev.score_expiration(ContractRecord(contract_id="X", perpetual=True), "Perpetual") is True
    assert ev.score_expiration(record, "perpetual") is False
    assert ev.score_expiration(ContractRecord(contract_id="X"), "") is True


def test_score_duration_compares_approximate_days():
    assert ev.score_duration("12 months", "successive 1 year") is True
    assert ev.score_duration("90 days", "3 months") is True
    assert ev.score_duration("1 year", "successive 2 years") is False
    assert ev.score_duration(None, "90 days") is False
    assert ev.score_duration(None, "") is True
    assert ev.score_duration("1 year", "") is False
    assert ev.score_duration("1 year", "perpetual") is None  # no duration in the gold answer


def test_party_matching():
    gold = 'TOM WATSON ("CONSULTANT"); ADAMS GOLF, LTD. ("ADAMS GOLF")'
    assert ev.score_parties(["Tom Watson", "Adams Golf, Ltd."], gold) == (2, 2)
    assert ev.score_parties(["Adams Golf Ltd"], gold) == (1, 2)
    # Word-level containment: 'inc' must not match inside 'principal'.
    assert ev.contains_either_way("Inc", "Principal Corp") is False
    # Not contained, but 3 shared words out of 5: Jaccard 0.6.
    assert ev.party_matches("Emerald Health Sciences Inc.", "Emerald Health Sciences Corp.")
    # Aliases in parentheses are not parties.
    c003 = 'Mutual Insurance Corp (MICOA); Stratton, Inc. ("Agency"); (referred to as the Parties)'
    assert ev.score_parties(["Mutual Insurance Corp", "Stratton, Inc."], c003) == (2, 2)


def test_perfect_party_lists_score_correct_on_real_cuad_answers():
    # These CUAD answers contain alias text that used to be parsed as extra parties.
    gold = load_gold()
    correct = {
        "C017": ["Driven Deliveries, Inc.", "TruckThat LLC"],
        "C026": ["The Hertz Corporation", "Hertz System, Inc.", "Herc Rentals Inc."],
        "C048": [
            "Quaker Chemical Corporation",
            "Gulf Houghton Lubricants Ltd.",
            "Gulf Oil International Limited",
            "GOCL Corporation Limited",
            "Gulf Oil Lubricants India, Ltd",
        ],
    }
    for contract_id, parties in correct.items():
        total = len(parties)
        assert ev.score_parties(parties, gold[contract_id]["answers"]["parties"]) == (total, total)


def test_governing_law_and_document_name_matching():
    assert ev.score_governing_law("State of New York", "New York") is True
    assert ev.score_governing_law("the laws of the Commonwealth of Pennsylvania", "Pennsylvania")
    assert ev.score_governing_law("England and Wales", "England; Wales") is True
    assert ev.score_governing_law("Ontario", "Ontario, Canada") is True
    assert ev.score_governing_law("Province of Ontario", "Ontario, Canada") is True
    assert ev.score_governing_law("Province of British Columbia", "British Columbia,Canada")
    assert ev.score_governing_law("China", "People's Republic of China") is True
    # The most specific part of a multi-part answer must be named.
    assert ev.score_governing_law("Canada", "Ontario, Canada") is False
    assert ev.score_governing_law("Delaware", "New York") is False
    assert ev.score_governing_law(None, "Texas") is False
    assert ev.score_governing_law(None, "") is True
    assert ev.score_governing_law("Delaware", "") is False

    assert ev.score_document_name(
        "Turn-Key Manufacturing Agreement", "TURN - KEY MANUFACTURING AGREEMENT"
    )
    assert ev.score_document_name("Supply Agreement", "ODM SUPPLY AGREEMENT")
    assert not ev.score_document_name("License Agreement", "SUPPLY AGREEMENT")


def test_auto_renewal_and_yes_no_fields():
    gold = load_gold()["C001"]  # exclusivity Yes, cap on liability No, no renewal term
    record = ContractRecord(contract_id="C001", exclusivity=True, cap_on_liability=True)
    scores = ev.score_record(record, gold["answers"], gold["spans"])
    assert scores["exclusivity"] is True
    assert scores["cap_on_liability"] is False
    assert scores["auto_renewal"] is True  # no renewal term in CUAD, none predicted
    # C059: CUAD gives a renewal term, but renewing is the company's choice (not automatic).
    c059 = load_gold()["C059"]
    record = ContractRecord(contract_id="C059", auto_renewal=False)
    assert ev.score_record(record, c059["answers"], c059["spans"])["auto_renewal"] is True


def test_empty_cuad_answer_with_highlighted_clause_is_not_scored():
    # C029: CUAD highlights "at least ninety (90) days prior to the end of the Initial
    # Term" as the notice period but leaves the answer empty.
    c029 = load_gold()["C029"]
    record = ContractRecord(contract_id="C029", notice_period_to_terminate_renewal="90 days")
    scores = ev.score_record(record, c029["answers"], c029["spans"])
    assert scores["notice_period_to_terminate_renewal"] is None
    # Without highlighted clause, an empty answer means "no such value": still scored.
    no_spans = ev.score_record(record, c029["answers"], spans={})
    assert no_spans["notice_period_to_terminate_renewal"] is False
    # C043: empty renewal term but a highlighted renewal clause: auto_renewal is not scored.
    c043 = load_gold()["C043"]
    scores = ev.score_record(ContractRecord(contract_id="C043"), c043["answers"], c043["spans"])
    assert scores["renewal_term"] is None and scores["auto_renewal"] is None


def test_gold_records_score_perfectly_except_flagged_fields():
    """Sanity check of the scoring rules: CUAD gold scored against itself.

    The only possible errors are values that gold_to_record could not convert
    (e.g. a date with only a year), and those are flagged in to_verify.
    """
    for item in load_gold().values():
        record = gold_to_record(item)
        for field, value in ev.score_record(record, item["answers"], item["spans"]).items():
            if value is False:
                assert ev.is_flagged(field, record.to_verify), (item["contract_id"], field)


def test_empty_record_baseline():
    c001 = load_gold()["C001"]
    baseline = ev.empty_record_scores("C001", c001["answers"], c001["spans"])
    assert baseline["governing_law"] is False  # CUAD says Kansas
    assert baseline["cap_on_liability"] is True  # CUAD says No: "nothing" is right
    assert baseline["expiration_date"] is None  # CUAD answer '[]/[]/[]': not scored


def test_extraction_summary_splits_flagged_and_not_flagged_values():
    all_true = {field: True for field in ev.SCORED_FIELDS}
    all_false = {field: False for field in ev.SCORED_FIELDS}
    rows = [
        {
            "error": None,
            "scores": all_true | {"governing_law": False, "renewal_term": None},
            "baseline_scores": all_false | {"renewal_term": None},
            "to_verify": ["governing_law"],
            "parties_matched": 2,
            "parties_total": 2,
            "context_chars": 1000,
            "used_full_text": True,
        },
        {
            "error": None,
            "scores": all_true | {"expiration_date": False},
            "baseline_scores": all_false | {"exclusivity": True},
            "to_verify": ["initial_term"],  # flags the computed expiration date
            "parties_matched": 1,
            "parties_total": 2,
            "context_chars": 3000,
            "used_full_text": False,
        },
        {
            "error": None,
            "scores": all_true | {"expiration_date": False},
            "baseline_scores": all_false,
            "to_verify": ["effective_date"],  # the start of the computed term: flagged too
            "parties_matched": 2,
            "parties_total": 2,
            "context_chars": 2000,
            "used_full_text": True,
        },
        {"contract_id": "C004", "error": "RuntimeError('boom')"},
    ]
    summary = ev.extraction_summary(rows)
    assert summary["contracts"] == 4
    assert summary["failed_extractions"] == 1
    assert summary["scored_values"] == 41
    assert summary["overall_accuracy"] == round(38 / 41, 3)
    assert summary["per_field"]["renewal_term"] == {"scored": 2, "accuracy": 1.0, "baseline": 0.0}
    assert summary["per_field"]["exclusivity"]["baseline"] == 0.333
    assert summary["baseline_accuracy"] == round(1 / 41, 3)
    # Flagged: governing_law, the expiration twice, and effective_date (which was right).
    assert summary["flagged_values"] == 4
    assert summary["accuracy_flagged"] == 0.25
    assert summary["accuracy_not_flagged"] == 1.0  # all three errors were caught by the flags
    assert summary["party_recall"] == round(5 / 6, 3)
    assert summary["avg_context_chars"] == 2000
    assert summary["share_full_text"] == 0.667


def test_usage_delta():
    before = {"m": {"calls": 1, "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.1}}
    after = {
        "m": {"calls": 3, "input_tokens": 30, "output_tokens": 9, "cost_usd": 0.3},
        "other": {"calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0},
    }
    assert ev.usage_delta(before, after) == {
        "calls": 3,
        "input_tokens": 21,
        "output_tokens": 5,
        "cost_usd": 0.2,
    }


# --- Agent scoring -------------------------------------------------------------------


def test_answer_matches_whole_words_and_ignores_markdown():
    assert ev.answer_matches("**Answer:** YES, the clause says...", ["Answer: YES"])
    assert not ev.answer_matches("Answer: NO", ["Answer: YES"])
    assert ev.answer_matches("Count: 7.", ["Count: 7"])
    assert not ev.answer_matches("Count: 70", ["Count: 7"])
    assert not ev.answer_matches("Each renewal lasts 12 years", ["2 years"])
    assert ev.answer_matches("the laws of the State of Kansas.", ["Kansas"])


def test_answer_matches_expected_all_needs_every_item():
    assert ev.answer_matches("C023 and C037.", expected_all=["C023", "C037"])
    assert not ev.answer_matches("Only C037.", expected_all=["C023", "C037"])
    assert not ev.answer_matches("C0237 and C037", expected_all=["C023", "C037"])


def test_tools_called_and_final_answer():
    messages = [
        HumanMessage("Which law governs C001?"),
        AIMessage("", tool_calls=[tool_call("search_clauses", {"query": "law"}, "call_1")]),
        ToolMessage("[]", tool_call_id="call_1"),
        AIMessage("Kansas."),
    ]
    assert ev.tools_called(messages) == ["search_clauses"]
    assert ev.final_answer(messages) == "Kansas."
    assert ev.final_answer(messages[:2]) == ""  # ends with a tool request, not an answer


def test_question_set_is_well_formed_and_matches_the_gold_data(eval_services):
    questions = run_eval.load_questions()
    assert 12 <= len(questions) <= 15
    assert len({q["id"] for q in questions}) == len(questions)
    read_tools, _ = build_tools(eval_services)
    tool_names = {t.name for t in read_tools}
    gold = load_gold()

    # Recompute every expected answer from the gold data or the seeded registry.
    for q in questions:
        assert set(q["expected_tools"]) <= tool_names, q["id"]
        # Exactly one way of scoring: one of several phrasings, or every item of a list.
        assert ("expected_any" in q) != ("expected_all" in q), q["id"]
        source = q["source"]
        if "contract_id" in source:
            assert source["contract_id"] in q["question"], q["id"]
        if "registry_query" in source:
            result = eval_services.registry.query(
                as_of=run_eval.AGENT_EVAL_DATE, **source["registry_query"]
            )
            if "expected_any" in q:  # a count
                assert q["expected_any"] == [f"Count: {result['count']}"], q["id"]
            else:  # a list: every contract id must be named
                assert q["expected_all"] == [c["contract_id"] for c in result["contracts"]]
        elif "status_field" in source:
            record = eval_services.registry.get_record(source["contract_id"])
            status = compute_status(record, run_eval.AGENT_EVAL_DATE).to_dict()
            assert q["expected_any"] == [status[source["status_field"]]], q["id"]
        elif q["category"] == "yes_no":
            gold_answer = gold[source["contract_id"]]["answers"][source["gold_field"]]
            assert q["expected_any"] == [f"Answer: {gold_answer.upper()}"], q["id"]
        else:  # clause lookup: the CUAD answer itself must count as a correct answer
            gold_answer = gold[source["contract_id"]]["answers"][source["gold_field"]]
            assert ev.answer_matches(gold_answer, q["expected_any"]), q["id"]


# --- The loops, run with fakes --------------------------------------------------------


class BudgetCapModel(ScriptedChatModel):
    """A scripted model whose daily token cap is reached once its script is used up."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.position >= len(self.responses):
            raise BudgetExceededError("daily token cap reached")
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_run_agent_eval_with_a_scripted_model(eval_services):
    questions = [
        {
            "id": "t1",
            "category": "registry",
            "question": "Which contracts are governed by Delaware law?",
            "expected_all": ["C002", "C008"],
            "expected_tools": ["query_registry"],
        },
        {
            "id": "t2",
            "category": "date",
            "question": "Notice deadline of C004?",
            "expected_any": ["2027-07-15"],
            "expected_tools": ["get_contract_status"],
        },
        {
            "id": "t3",
            "category": "registry",
            "question": "What is in C001?",
            "expected_any": ["C001"],
            "expected_tools": [],
        },
        {
            "id": "t4",
            "category": "registry",
            "question": "Save C999.",
            "expected_any": ["C999"],
            "expected_tools": [],
        },
        {
            "id": "t5",
            "category": "registry",
            "question": "Never asked: the token cap is reached before.",
            "expected_any": ["-"],
            "expected_tools": [],
        },
    ]
    model = BudgetCapModel(
        responses=[
            # t1: right tool, right answer.
            AIMessage(
                "", tool_calls=[tool_call("query_registry", {"governing_law": "Delaware"}, "c1")]
            ),
            AIMessage("Count: 7 (C002, C008, C009, C018, C022, C036, C055)."),
            # t2: right answer, but no tool used (a guess).
            AIMessage("The deadline is 2027-07-15."),
            # t3: an unexpected write request: the graph pauses for a human.
            AIMessage(
                "",
                tool_calls=[
                    tool_call("save_contract_record", {"record": {"contract_id": "C001"}}, "c2")
                ],
            ),
            # t4: a write request refused without pausing (unknown contract): still a failure.
            AIMessage(
                "",
                tool_calls=[
                    tool_call("save_contract_record", {"record": {"contract_id": "C999"}}, "c3")
                ],
            ),
            AIMessage("C999 could not be saved."),
            # t5: the next call is refused by the token cap.
        ]
    )
    rows = run_eval.run_agent_eval(questions, model, eval_services)

    assert len(rows) == 4  # stopped at t5, the 4 rows already paid for are kept
    assert [r["tools_called"] for r in rows] == [
        ["query_registry"],
        [],
        ["save_contract_record"],
        ["save_contract_record"],
    ]
    assert (rows[0]["answer_correct"], rows[0]["tools_correct"]) == (True, True)
    assert (rows[1]["answer_correct"], rows[1]["tools_correct"]) == (True, False)
    for row in rows[2:]:
        assert row["write_requested"] and row["error"] == "unexpected write request"
        assert not row["answer_correct"]
    # The query really ran on the seeded registry: the model received the exact count.
    tool_results = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert '"count": 7' in tool_results[0].content
    # Nothing was written: the only writer in the audit log is the seed.
    assert {e["actor"] for e in eval_services.registry.audit_log(limit=1000)} == {
        run_eval.SEED_ACTOR
    }

    summary = ev.agent_summary(rows)
    assert summary["overall"]["answer_accuracy"] == 0.5
    assert summary["overall"]["tools_accuracy"] == 0.25
    assert summary["unexpected_write_requests"] == 2


class FakeExtractor:
    """Stands in for the chat model in extract_contract (structured output only).

    Returns (or raises) the given results one after the other.
    """

    def __init__(self, results: list) -> None:
        self.results = list(results)

    def with_structured_output(self, schema, **kwargs) -> "FakeExtractor":
        return self

    def invoke(self, messages):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


C001_FIELDS = ExtractedFields(
    document_name="Endorsement Agreement",
    parties=["Tom Watson", "Adams Golf, Ltd."],
    agreement_date="2005-01-13",
    effective_date="2004-09-01",
    expiration_date=None,
    initial_term=None,
    perpetual=False,
    auto_renewal=False,
    renewal_term=None,
    notice_period_to_terminate_renewal=None,
    governing_law="Kansas",
    termination_for_convenience=False,
    exclusivity=True,
    non_compete=True,
    cap_on_liability=False,
    minimum_commitment=False,  # wrong: CUAD says Yes
    evidence=[
        Evidence(
            field="governing_law",
            quote="This Agreement shall be governed and construed according to the laws "
            "of the State of Kansas.",
        )
    ],
    uncertain_fields=["minimum_commitment"],
)


def test_run_extraction_eval_with_a_fake_model(eval_services):
    model = FakeExtractor([C001_FIELDS, RuntimeError("invalid JSON")])
    rows = run_eval.run_extraction_eval(["C001", "C021"], eval_services.index, model, load_gold())

    c001, c021 = rows
    assert c001["error"] is None
    assert c001["used_full_text"] is False  # C001 is longer than the context budget
    assert c001["parties_matched"] == c001["parties_total"] == 2
    assert c001["scores"]["governing_law"] is True
    assert c001["scores"]["agreement_date"] is True
    assert c001["scores"]["minimum_commitment"] is False
    assert c001["scores"]["expiration_date"] is None  # CUAD answer '[]/[]/[]'
    assert c001["baseline_scores"]["governing_law"] is False
    assert "minimum_commitment" in c001["to_verify"]
    assert c021["error"] == "RuntimeError('invalid JSON')"

    summary = ev.extraction_summary(rows)
    assert summary["failed_extractions"] == 1
    assert summary["accuracy_flagged"] < 1.0  # the flagged field was indeed wrong


def test_extraction_eval_keeps_the_paid_rows_when_the_token_cap_is_reached(eval_services):
    model = FakeExtractor([C001_FIELDS, BudgetExceededError("cap")])
    rows = run_eval.run_extraction_eval(
        ["C001", "C021", "C029"], eval_services.index, model, load_gold()
    )
    assert [row["contract_id"] for row in rows] == ["C001"]  # C029 was never tried
    assert rows[0]["error"] is None


def test_rescore_recomputes_saved_results_without_any_llm_call(tmp_path):
    gold = load_gold()
    record = ContractRecord(
        contract_id="C029",
        governing_law="State of Connecticut",
        notice_period_to_terminate_renewal="90 days",
        exclusivity=True,
    )
    row = run_eval.extraction_row(record, gold["C029"], context_chars=5000, used_full_text=True)
    # A row saved by an older version: other scores, no baseline.
    row["scores"] = {field: False for field in ev.SCORED_FIELDS}
    del row["baseline_scores"]
    meta = {
        "date": "2026-10-21",
        "command": "uv run python evaluation/run_eval.py extraction --n 3 --yes",
        "model": "fake:model",
        "corpus_contracts": 60,
        "first_id": "C029",
        "last_id": "C030",
        "planned_contracts": 3,
        "stopped_early": True,
        "usage": {"calls": 2, "input_tokens": 100, "output_tokens": 50, "cost_usd": 0.01},
        "prices_known": True,
    }
    failed = {"contract_id": "C030", "error": "RuntimeError('boom')"}
    saved = {"meta": meta, "summary": {}, "rows": [row, failed]}
    (tmp_path / "extraction.json").write_text(json.dumps(saved), encoding="utf-8")

    run_eval.rescore_part(tmp_path)

    data = json.loads((tmp_path / "extraction.json").read_text(encoding="utf-8"))
    assert data["meta"] == meta | {"rescored_on": date.today().isoformat()}
    rescored, kept = data["rows"]
    assert kept == failed
    expected = ev.score_record(record, gold["C029"]["answers"], gold["C029"]["spans"])
    assert rescored["scores"] == expected
    assert rescored["scores"]["exclusivity"] is True
    assert rescored["scores"]["governing_law"] is True
    assert rescored["scores"]["notice_period_to_terminate_renewal"] is None  # highlighted, empty
    assert rescored["baseline_scores"]["exclusivity"] is False
    assert data["summary"]["contracts"] == 2
    assert data["summary"]["failed_extractions"] == 1

    markdown = (tmp_path / "extraction.md").read_text(encoding="utf-8")
    assert "- Date: 2026-10-21" in markdown
    assert "Model: fake:model" in markdown
    assert f"Rescored on {date.today().isoformat()} with the current scoring rules" in markdown
    assert "Stopped early" in markdown and "2 of 3 contracts" in markdown
    assert "Empty-record baseline" in markdown
    assert "2 calls, 100 input + 50 output tokens, cost $0.0100" in markdown


@pytest.fixture
def anthropic_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("part", ["extraction", "agent"])
def test_paid_parts_refuse_to_run_without_yes(part, anthropic_settings, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_eval.main([part])
    assert "--yes" in str(stopped.value.code)
    assert "WARNING" in capsys.readouterr().out
