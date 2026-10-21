"""Scoring rules for the evaluation harness (`evaluation/run_eval.py`).

Three evaluations, from the cheapest to the most expensive:
1. retrieval:  does semantic search find the passage that CUAD experts marked?
               (no LLM: free and deterministic);
2. extraction: are the fields extracted by the LLM equal to the CUAD answers?
3. agent:      does the agent answer test questions correctly, with the right tools?

This module only contains the scoring rules, written as small pure functions
(no LLM call, no file access), so that each rule can be unit-tested and explained
on its own. The loops that call the index, the LLM and the agent are in
`evaluation/run_eval.py`.

Convention: a score is True (correct), False (wrong) or None (not scored, because
the CUAD answer itself cannot be used, e.g. an unknown date written "[]/[]/[]").
"""

import re
from collections.abc import Sequence
from datetime import date

from langchain_core.messages import AIMessage, BaseMessage

from contract_agent.calculations import initial_term_end, parse_duration
from contract_agent.cuad_gold import (
    gold_auto_renewal,
    is_perpetual,
    parse_gold_bool,
    parse_gold_date,
    parse_gold_parties,
)
from contract_agent.schema import ContractRecord


def share(count: int, total: int) -> float | None:
    """count / total rounded to 3 decimals, or None when there is nothing to count."""
    return round(count / total, 3) if total else None


# --- 1. Retrieval --------------------------------------------------------------

# CUAD category (key of "spans" in gold.jsonl) -> key of extraction.FIELD_QUERIES,
# i.e. the search query that the extraction uses to find that kind of clause.
CATEGORY_TO_QUERY = {
    "Parties": "parties",
    "Agreement Date": "dates",
    "Effective Date": "dates",
    "Expiration Date": "term",
    "Renewal Term": "renewal",
    "Notice Period To Terminate Renewal": "renewal",
    "Governing Law": "governing_law",
    "Termination For Convenience": "termination_for_convenience",
    "Exclusivity": "exclusivity",
    "Non-Compete": "non_compete",
    "Cap On Liability": "cap_on_liability",
    "Minimum Commitment": "minimum_commitment",
}

RECALL_KS = (1, 3, 5)


def overlaps(start: int, end: int, span: list[int]) -> bool:
    """True if the chunk [start, end) and the gold span [span[0], span[1]) share a character."""
    return start < span[1] and span[0] < end


def score_retrieval(
    hits: list[tuple[int, int]], spans: list[list[int]], preamble_chars: int
) -> dict:
    """Score one (contract, category) pair.

    `hits` are the (start, end) offsets of the retrieved chunks, best first;
    `spans` are the gold clause spans. Returns:
    * rank: 1-based rank of the first chunk that overlaps a gold span (None if no chunk does);
    * n_spans / n_spans_in_preamble: how many gold spans there are, and how many lie
      entirely inside the first `preamble_chars` characters (always sent to the LLM).
    """
    rank = None
    for position, (start, end) in enumerate(hits, start=1):
        if any(overlaps(start, end, span) for span in spans):
            rank = position
            break
    return {
        "rank": rank,
        "n_spans": len(spans),
        "n_spans_in_preamble": sum(1 for span in spans if span[1] <= preamble_chars),
    }


def _retrieval_stats(rows: list[dict], ks: tuple[int, ...]) -> dict:
    stats = {"pairs": len(rows)}
    for k in ks:
        found = sum(1 for row in rows if row["rank"] is not None and row["rank"] <= k)
        stats[f"recall@{k}"] = share(found, len(rows))
    n_spans = sum(row["n_spans"] for row in rows)
    stats["gold_spans"] = n_spans
    stats["spans_in_preamble"] = share(sum(row["n_spans_in_preamble"] for row in rows), n_spans)
    return stats


def retrieval_summary(rows: list[dict], ks: tuple[int, ...] = RECALL_KS) -> dict:
    """Recall@k per CUAD category and overall. Each row has a "category" + `score_retrieval` keys.

    recall@k = share of (contract, category) pairs where a relevant chunk is in the top k.
    """
    categories = [c for c in CATEGORY_TO_QUERY if any(row["category"] == c for row in rows)]
    return {
        "per_category": {
            c: _retrieval_stats([row for row in rows if row["category"] == c], ks)
            for c in categories
        },
        "overall": _retrieval_stats(rows, ks),
    }


# --- 2. Extraction -------------------------------------------------------------

YES_NO_FIELDS = [
    "termination_for_convenience",
    "exclusivity",
    "non_compete",
    "cap_on_liability",
    "minimum_commitment",
]

# The fields compared with CUAD, in report order.
SCORED_FIELDS = [
    "document_name",
    "parties",
    "agreement_date",
    "effective_date",
    "expiration_date",
    "renewal_term",
    "notice_period_to_terminate_renewal",
    "auto_renewal",
    "governing_law",
    *YES_NO_FIELDS,
]

# Fields whose CUAD answer is a free value, with their CUAD category (key of "spans").
ANSWER_CATEGORIES = {
    "agreement_date": "Agreement Date",
    "effective_date": "Effective Date",
    "expiration_date": "Expiration Date",
    "renewal_term": "Renewal Term",
    "notice_period_to_terminate_renewal": "Notice Period To Terminate Renewal",
    "governing_law": "Governing Law",
}

# Two durations are "equal" if they differ by at most 5% (so '90 days' = '3 months',
# which Duration.approx_days counts as 91.25 days).
DURATION_TOLERANCE = 0.05

# Party names match if they share at least 60% of their words (Jaccard index).
PARTY_JACCARD_THRESHOLD = 0.6


def normalize(text: str | None) -> str:
    """Lowercase, keep only letters and digits, single spaces: 'TURN - KEY' -> 'turn key'."""
    return " ".join(re.findall(r"[^\W_]+", (text or "").lower()))


def contains_either_way(a: str | None, b: str | None) -> bool:
    """True if one normalized text contains the other, as whole words.

    The spaces added around both texts stop 'inc' from matching inside 'principal'.
    """
    a, b = f" {normalize(a)} ", f" {normalize(b)} "
    if not a.strip() or not b.strip():
        return False
    return a in b or b in a


def token_jaccard(a: str, b: str) -> float:
    """Shared words / all words (0 = nothing in common, 1 = same set of words)."""
    words_a, words_b = set(normalize(a).split()), set(normalize(b).split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def score_document_name(predicted: str | None, gold_text: str) -> bool:
    if not gold_text.strip():
        return not predicted
    return contains_either_way(predicted, gold_text)


def party_matches(predicted: str, gold: str) -> bool:
    return (
        contains_either_way(predicted, gold)
        or token_jaccard(predicted, gold) >= PARTY_JACCARD_THRESHOLD
    )


def score_parties(predicted: list[str], gold_text: str) -> tuple[int, int]:
    """Return (gold parties found among the predicted ones, number of gold parties).

    Redacted names such as '[*]' have no letters left after `normalize`: they are skipped.
    """
    gold_parties = [name for name in parse_gold_parties(gold_text) if normalize(name)]
    matched = sum(1 for gold in gold_parties if any(party_matches(p, gold) for p in predicted))
    return matched, len(gold_parties)


def score_date(predicted: date | None, gold_text: str) -> bool | None:
    """Compare a date with a CUAD date answer.

    * empty gold ('' = no such date in the contract): correct only if we predict None;
    * full gold date ('1/13/05'): compare the exact day;
    * partial gold ('[]/[]/2020', '07/[]/2013') or unparsable gold ('[]/[]/[]'): not
      scored (None). The contract does not give the day, our schema only stores full
      dates and the extraction must not invent a day, so there is no right answer.
    """
    if not gold_text.strip():
        return predicted is None
    gold = parse_gold_date(gold_text)
    if gold is None or gold.day is None:
        return None
    return predicted == gold.day


def score_expiration(record: ContractRecord, gold_text: str) -> bool | None:
    """Compare the end of the initial term *computed by Python* with the CUAD answer.

    Using `initial_term_end` checks the whole chain: an extracted start date plus an
    extracted '5 years' term must give the CUAD expiration date.
    """
    if is_perpetual(gold_text):
        return record.perpetual
    return score_date(initial_term_end(record), gold_text)


def score_duration(predicted_text: str | None, gold_text: str) -> bool | None:
    """Compare two durations in approximate days ('successive 1 year' vs '12 months').

    Empty gold: correct only if we predict nothing. A gold answer without a number
    and a unit (e.g. 'perpetual') is not scored.
    """
    if not gold_text.strip():
        return not predicted_text
    gold = parse_duration(gold_text)
    if gold is None:
        return None
    predicted = parse_duration(predicted_text)
    if predicted is None:
        return False
    a, b = predicted.approx_days(), gold.approx_days()
    return abs(a - b) <= DURATION_TOLERANCE * max(a, b)


# Words that do not name a jurisdiction: 'the laws of the State of New York' = 'New York'.
LAW_FILLER_WORDS = {"the", "law", "laws", "of", "and", "state", "province", "commonwealth"}


def jurisdiction_words(text: str | None) -> set[str]:
    return set(normalize(text).split()) - LAW_FILLER_WORDS


def score_governing_law(predicted: str | None, gold_text: str) -> bool:
    """True if all the words of the shorter answer appear in the longer one.

    Filler words are ignored, so 'State of New York' matches 'New York' and 'Province of
    Ontario' matches 'Ontario, Canada'. When the gold answer has several parts, the
    first one (the most specific) must be named: 'Canada' does not match 'Ontario, Canada'.
    """
    if not gold_text.strip():
        return not predicted
    predicted_words, gold_words = jurisdiction_words(predicted), jurisdiction_words(gold_text)
    if not predicted_words:
        return False
    parts = [part for part in re.split(r"[,;]", gold_text) if part.strip()]
    if len(parts) > 1 and not jurisdiction_words(parts[0]) <= predicted_words:
        return False
    return predicted_words <= gold_words or gold_words <= predicted_words


def score_record(record: ContractRecord, answers: dict, spans: dict) -> dict[str, bool | None]:
    """Score every field of one extracted record against the CUAD gold of that contract.

    `answers` and `spans` are the two parts of the contract's line in gold.jsonl.
    """
    matched, total = score_parties(record.parties, answers["parties"])
    scores = {
        "document_name": score_document_name(record.document_name, answers["document_name"]),
        # The parties field is correct only if every gold party was found.
        "parties": matched == total if total else None,
        "agreement_date": score_date(record.agreement_date, answers["agreement_date"]),
        "effective_date": score_date(record.effective_date, answers["effective_date"]),
        "expiration_date": score_expiration(record, answers["expiration_date"]),
        "renewal_term": score_duration(record.renewal_term, answers["renewal_term"]),
        "notice_period_to_terminate_renewal": score_duration(
            record.notice_period_to_terminate_renewal,
            answers["notice_period_to_terminate_renewal"],
        ),
        "auto_renewal": record.auto_renewal
        == gold_auto_renewal(record.contract_id, answers["renewal_term"]),
        "governing_law": score_governing_law(record.governing_law, answers["governing_law"]),
    }
    for field in YES_NO_FIELDS:
        scores[field] = getattr(record, field) == parse_gold_bool(answers[field])

    # CUAD highlighted a clause but wrote no answer (e.g. the 90-day notice of C029): an
    # empty answer then does not mean "no such value", so the field is not scored.
    unanswered = {
        field
        for field, category in ANSWER_CATEGORIES.items()
        if not answers[field].strip() and category in spans
    }
    if "renewal_term" in unanswered:
        unanswered.add("auto_renewal")  # derived from the renewal term
    return {field: None if field in unanswered else score for field, score in scores.items()}


def empty_record_scores(contract_id: str, answers: dict, spans: dict) -> dict[str, bool | None]:
    """Scores of an empty extraction (every value None or False): the baseline.

    It is right whenever CUAD says a clause is absent, so a field's accuracy only
    means something next to this number.
    """
    return score_record(ContractRecord(contract_id=contract_id), answers, spans)


# The computed expiration depends on several extracted fields (start date + initial
# term, or the explicit date): it counts as "flagged" if any of them is in `to_verify`.
FLAG_SOURCES = {
    "expiration_date": [
        "expiration_date",
        "initial_term",
        "perpetual",
        "effective_date",
        "agreement_date",
    ]
}


def is_flagged(field: str, to_verify: list[str]) -> bool:
    return any(name in to_verify for name in FLAG_SOURCES.get(field, [field]))


def extraction_summary(rows: list[dict]) -> dict:
    """Aggregate the per-contract results of the extraction evaluation.

    Each row has "error" (None if the extraction worked) and, when it worked,
    "scores" (from `score_record`), "baseline_scores" (from `empty_record_scores`),
    "to_verify", "parties_matched", "parties_total", "context_chars" and "used_full_text".

    The flagged / not flagged split shows whether `to_verify` catches the errors:
    ideally, accuracy is high on fields not flagged and low on flagged ones.
    """
    ok = [row for row in rows if row["error"] is None]

    def accuracy(key: str, fields: list[str]) -> tuple[int, float | None]:
        """(number of scored values, accuracy) of row[key] ("scores" or "baseline_scores")."""
        values = [row[key][f] for row in ok for f in fields if row[key][f] is not None]
        return len(values), share(sum(values), len(values))

    per_field = {}
    for field in SCORED_FIELDS:
        scored, field_accuracy = accuracy("scores", [field])
        per_field[field] = {
            "scored": scored,
            "accuracy": field_accuracy,
            "baseline": accuracy("baseline_scores", [field])[1],
        }

    all_values, flagged, not_flagged = [], [], []
    for row in ok:
        for field, value in row["scores"].items():
            if value is None:
                continue
            all_values.append(value)
            if is_flagged(field, row["to_verify"]):
                flagged.append(value)
            else:
                not_flagged.append(value)

    return {
        "contracts": len(rows),
        "failed_extractions": len(rows) - len(ok),
        "scored_values": len(all_values),
        "overall_accuracy": share(sum(all_values), len(all_values)),
        "baseline_accuracy": accuracy("baseline_scores", SCORED_FIELDS)[1],
        "per_field": per_field,
        "party_recall": share(
            sum(row["parties_matched"] for row in ok), sum(row["parties_total"] for row in ok)
        ),
        "flag_rate": share(len(flagged), len(all_values)),
        "accuracy_not_flagged": share(sum(not_flagged), len(not_flagged)),
        "accuracy_flagged": share(sum(flagged), len(flagged)),
        "flagged_values": len(flagged),
        "avg_context_chars": round(sum(row["context_chars"] for row in ok) / len(ok))
        if ok
        else None,
        "share_full_text": share(sum(1 for row in ok if row["used_full_text"]), len(ok)),
    }


def usage_delta(before: dict, after: dict) -> dict:
    """Calls, tokens and cost spent between two `usage.summarize_usage` snapshots."""
    delta = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    for model, totals in after.items():
        previous = before.get(model, {})
        for key in delta:
            delta[key] += totals[key] - previous.get(key, 0)
    delta["cost_usd"] = round(delta["cost_usd"], 4)
    return delta


# --- 3. Agent ------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    """Lowercase, drop markdown emphasis (* _ `) and collapse whitespace.

    So '**Answer:** YES' becomes 'answer: yes'.
    """
    return " ".join(re.sub(r"[*_`]", "", text).lower().split())


def contains_words(answer: str, expected: str) -> bool:
    """True if `expected` appears in the answer as whole words, markdown ignored.

    'count: 7' does not match 'count: 70', and '2 years' does not match '12 years'.
    """
    pattern = rf"(?<!\w){re.escape(normalize_answer(expected))}(?!\w)"
    return re.search(pattern, normalize_answer(answer)) is not None


def answer_matches(
    answer: str, expected_any: Sequence[str] = (), expected_all: Sequence[str] = ()
) -> bool:
    """True if one of `expected_any` and every one of `expected_all` appear in the answer.

    `expected_any` lists equivalent phrasings ('12 months', 'twelve months');
    `expected_all` is for lists, where every expected contract id must be named.
    """
    if expected_any and not any(contains_words(answer, e) for e in expected_any):
        return False
    return all(contains_words(answer, e) for e in expected_all)


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Names of the tools the model asked for, in order (read from the message history)."""
    return [
        call["name"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def final_answer(messages: list[BaseMessage]) -> str:
    """Text of the last AI message, or '' if the conversation does not end with an answer."""
    if messages and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls:
        return messages[-1].text
    return ""


def _agent_stats(rows: list[dict]) -> dict:
    return {
        "questions": len(rows),
        "answer_accuracy": share(sum(row["answer_correct"] for row in rows), len(rows)),
        "tools_accuracy": share(sum(row["tools_correct"] for row in rows), len(rows)),
        "both_correct": share(
            sum(row["answer_correct"] and row["tools_correct"] for row in rows), len(rows)
        ),
    }


def agent_summary(rows: list[dict]) -> dict:
    """Accuracy overall and per question category. Rows come from run_eval.run_agent_eval."""
    categories = sorted({row["category"] for row in rows})
    return {
        "overall": _agent_stats(rows),
        "per_category": {
            c: _agent_stats([row for row in rows if row["category"] == c]) for c in categories
        },
        "errors": sum(1 for row in rows if row["error"]),
        "unexpected_write_requests": sum(1 for row in rows if row["write_requested"]),
        "avg_tool_calls": round(sum(len(row["tools_called"]) for row in rows) / len(rows), 2)
        if rows
        else None,
    }
