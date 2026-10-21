"""Evaluation harness: retrieval (free), extraction and agent (LLM, paid).

Usage:
    uv run python evaluation/run_eval.py retrieval
    uv run python evaluation/run_eval.py extraction --n 30 --yes
    uv run python evaluation/run_eval.py agent --yes
    uv run python evaluation/run_eval.py all --yes
    uv run python evaluation/run_eval.py rescore

Each part writes evaluation/results/<part>.json (every detail) and <part>.md
(summary tables, also printed). The scoring rules themselves are small pure
functions in src/contract_agent/evaluation.py; this file only runs the loops
and writes the reports.

The extraction and agent parts call the configured LLM and cost money: they
print a warning and stop unless --yes is given. If the daily token cap is reached
(or Ctrl+C is pressed) during a run, the results already obtained are saved.
`rescore` is free: it scores the saved extraction results again with the current
rules, without any LLM call.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from contract_agent import evaluation as ev
from contract_agent.calculations import initial_term_end
from contract_agent.config import get_settings
from contract_agent.corpus import load_manifest
from contract_agent.cuad_gold import gold_to_record, load_gold
from contract_agent.extraction import (
    FIELD_QUERIES,
    HITS_PER_QUERY,
    MAX_CONTEXT_CHARS,
    PREAMBLE_CHARS,
    extract_contract,
)
from contract_agent.graph import build_graph
from contract_agent.llm import get_chat_model, get_usage_tracker
from contract_agent.registry import Registry
from contract_agent.schema import ContractRecord
from contract_agent.tools import WRITE_TOOL_NAMES, Services
from contract_agent.usage import BudgetExceededError, summarize_usage
from contract_agent.vector_store import ClauseIndex

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"

RETRIEVAL_K = 5
# Fixed "today" for the agent evaluation, so that expected dates and counts never change.
AGENT_EVAL_DATE = date(2026, 10, 20)
# Same actor as scripts/seed_registry.py, so seeded records are never mistaken for reviews.
SEED_ACTOR = "cuad-gold-seed"
EMBEDDING_LABEL = "all-MiniLM-L6-v2 (Chroma default, ONNX, runs locally)"

# Errors after which every following LLM call would fail too (daily token cap reached,
# Ctrl+C): the loops stop there but keep the results already paid for.
STOP_RUN = (BudgetExceededError, KeyboardInterrupt)


# --- The three evaluation loops ---------------------------------------------------


def run_retrieval_eval(
    index: ClauseIndex, gold: dict[str, dict], k: int = RETRIEVAL_K
) -> list[dict]:
    """One row per (contract, CUAD category that has gold spans in that contract)."""
    rows = []
    for contract_id in sorted(gold):
        for category, spans in gold[contract_id]["spans"].items():
            query_key = ev.CATEGORY_TO_QUERY[category]
            hits = index.search(FIELD_QUERIES[query_key], contract_id=contract_id, k=k)
            score = ev.score_retrieval([(h.start, h.end) for h in hits], spans, PREAMBLE_CHARS)
            rows.append(
                {"contract_id": contract_id, "category": category, "query": query_key, **score}
            )
    return rows


def extraction_row(
    record: ContractRecord, gold_item: dict, context_chars: int, used_full_text: bool
) -> dict:
    """One scored row of extraction.json. `gold_item` has the CUAD "answers" and "spans"."""
    answers, spans = gold_item["answers"], gold_item["spans"]
    matched, total = ev.score_parties(record.parties, answers["parties"])
    term_end = initial_term_end(record)
    return {
        "contract_id": record.contract_id,
        "error": None,
        "scores": ev.score_record(record, answers, spans),
        "baseline_scores": ev.empty_record_scores(record.contract_id, answers, spans),
        "to_verify": record.to_verify,
        "parties_matched": matched,
        "parties_total": total,
        "context_chars": context_chars,
        "used_full_text": used_full_text,
        "computed_term_end": term_end.isoformat() if term_end else None,
        "predicted": record.model_dump(mode="json"),
        "gold": answers,
    }


def run_extraction_eval(
    contract_ids: list[str], index: ClauseIndex, model: BaseChatModel, gold: dict[str, dict]
) -> list[dict]:
    """Extract each contract with the LLM and score every field against CUAD."""
    rows = []
    for contract_id in contract_ids:
        print(f"  extracting {contract_id}...", flush=True)
        try:
            result = extract_contract(contract_id, index, model)
        except STOP_RUN as error:
            print(f"Stopped early: {error!r}")
            break
        except Exception as error:  # one failure must not lose the rest of a paid run
            rows.append({"contract_id": contract_id, "error": repr(error)})
            continue
        rows.append(
            extraction_row(
                result.record, gold[contract_id], result.context_chars, result.used_full_text
            )
        )
    return rows


def rescore_rows(rows: list[dict], gold: dict[str, dict]) -> list[dict]:
    """Score saved extraction rows again with the current rules (no LLM call).

    Each row keeps its saved predicted record and CUAD answers; the clause spans, not
    saved in the rows, come from gold.jsonl. Failed extractions are kept as they are.
    """
    rescored = []
    for row in rows:
        if row["error"] is not None:
            rescored.append(row)
            continue
        record = ContractRecord.model_validate(row["predicted"])
        gold_item = {"answers": row["gold"], "spans": gold[row["contract_id"]]["spans"]}
        rescored.append(
            extraction_row(record, gold_item, row["context_chars"], row["used_full_text"])
        )
    return rescored


def seeded_registry(gold: dict[str, dict]) -> Registry:
    """A temporary in-memory registry filled from the CUAD gold labels.

    Same idea as scripts/seed_registry.py, but the real data/registry.sqlite is
    never touched, and every run starts from exactly the same records.
    """
    registry = Registry(":memory:")
    for item in gold.values():
        registry.save_record(gold_to_record(item), validated_by=SEED_ACTOR)
    return registry


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_agent_eval(
    questions: list[dict],
    model: BaseChatModel,
    services: Services,
    as_of: date = AGENT_EVAL_DATE,
) -> list[dict]:
    """Ask every question to the agent and score the answer and the tools it used.

    A question has `expected_any` (one of these strings must appear in the answer),
    `expected_all` (every one must appear, for lists), or both.
    """
    graph = build_graph(model, services, today=lambda: as_of)
    rows = []
    for question in questions:
        # One fresh conversation thread per question: no memory between questions.
        config = {"configurable": {"thread_id": f"eval-{question['id']}"}}
        error = None
        try:
            graph.invoke({"messages": [HumanMessage(question["question"])]}, config)
        except STOP_RUN as stop:
            print(f"Stopped early: {stop!r}")
            break
        except Exception as exc:  # record the failure and go on with the next question
            error = repr(exc)

        # Read the conversation back from the checkpointer (this also works after an error).
        messages = graph.get_state(config).values.get("messages", [])
        answer = ev.final_answer(messages)
        called = ev.tools_called(messages)
        # Every question is read-only: asking to write is a failure, whether the graph
        # paused for a reviewer or refused an invalid record.
        write_requested = any(name in WRITE_TOOL_NAMES for name in called)
        if write_requested:
            error = "unexpected write request"
        expected_any = question.get("expected_any", [])
        expected_all = question.get("expected_all", [])
        rows.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "expected_any": expected_any,
                "expected_all": expected_all,
                "expected_tools": question["expected_tools"],
                "answer": answer,
                "tools_called": called,
                "answer_correct": error is None
                and ev.answer_matches(answer, expected_any, expected_all),
                "tools_correct": error is None and set(question["expected_tools"]) <= set(called),
                "write_requested": write_requested,
                "error": error,
            }
        )
    return rows


# --- Reports ---------------------------------------------------------------------


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def report_header(title: str, meta: dict, lines: list[str]) -> list[str]:
    return [
        f"# {title}",
        "",
        f"- Date: {meta['date']}",
        f"- Command: `{meta['command']}`",
        *[f"- {line}" for line in lines],
        "",
    ]


def usage_line(usage: dict, prices_known: bool) -> str:
    cost = (
        f"${usage['cost_usd']:.4f}"
        if prices_known
        else "unknown (set LLM_PRICE_INPUT_PER_MTOK and LLM_PRICE_OUTPUT_PER_MTOK)"
    )
    return (
        f"LLM usage: {usage['calls']} calls, {usage['input_tokens']:,} input + "
        f"{usage['output_tokens']:,} output tokens, cost {cost}"
    )


def retrieval_markdown(summary: dict, meta: dict) -> str:
    lines = report_header(
        "Retrieval evaluation",
        meta,
        [
            f"Corpus: {meta['contracts']} CUAD contracts, {meta['chunks']} chunks in the index",
            f"Embedding model: {EMBEDDING_LABEL}; LLM: not used (free, deterministic)",
            f"Method: for each (contract, CUAD category with gold spans), the category's "
            f"extraction query is searched within that contract (k={RETRIEVAL_K}); a hit is a "
            "retrieved chunk that overlaps a gold span",
        ],
    )
    lines += [
        f"| Category | Pairs | Recall@1 | Recall@3 | Recall@5 | Gold spans | "
        f"Spans in first {PREAMBLE_CHARS} chars |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [*summary["per_category"].items(), ("**Overall**", summary["overall"])]
    for name, s in rows:
        lines.append(
            f"| {name} | {s['pairs']} | {pct(s['recall@1'])} | {pct(s['recall@3'])} | "
            f"{pct(s['recall@5'])} | {s['gold_spans']} | {pct(s['spans_in_preamble'])} |"
        )
    lines += [
        "",
        f"Extraction context: contracts of at most {MAX_CONTEXT_CHARS} characters are sent in "
        f"full ({meta['contracts_sent_in_full']} of {meta['contracts']}); for the others the LLM "
        f"sees the first {PREAMBLE_CHARS} characters plus the top {HITS_PER_QUERY} chunks of "
        "each query (within a character budget): what it can find lies between recall@1 and "
        "recall@3, plus the clauses already in the preamble.",
        "",
    ]
    return "\n".join(lines)


def extraction_markdown(summary: dict, meta: dict) -> str:
    header = [
        f"Model: {meta['model']}",
        f"Corpus: {meta['corpus_contracts']} CUAD contracts; evaluated on "
        f"{summary['contracts']} ({meta['first_id']} to {meta['last_id']})",
        "Gold: CUAD expert answers (see evaluation/README.md for the matching rules)",
    ]
    if meta.get("stopped_early"):
        header.append(
            f"Stopped early (daily token cap or Ctrl+C): {summary['contracts']} of "
            f"{meta['planned_contracts']} contracts done"
        )
    if meta.get("rescored_on"):
        header.append(
            f"Rescored on {meta['rescored_on']} with the current scoring rules "
            "(`uv run python evaluation/run_eval.py rescore`, no LLM call)"
        )
    lines = report_header("Extraction evaluation", meta, header)
    lines += [
        "| Field | Scored | Accuracy | Empty-record baseline |",
        "|---|---:|---:|---:|",
    ]
    for field, s in summary["per_field"].items():
        lines.append(f"| {field} | {s['scored']} | {pct(s['accuracy'])} | {pct(s['baseline'])} |")
    lines += [
        f"| **All fields** | {summary['scored_values']} | {pct(summary['overall_accuracy'])} "
        f"| {pct(summary['baseline_accuracy'])} |",
        "",
        "- Empty-record baseline: the score of an extraction that returns nothing (every "
        "value None or False), which is right whenever CUAD says the clause is absent",
        f"- Party recall (gold parties found): {pct(summary['party_recall'])}",
        f"- Flag rate (`to_verify`): {pct(summary['flag_rate'])} of scored values",
        f"- Accuracy on values NOT flagged: {pct(summary['accuracy_not_flagged'])}; "
        f"on flagged values: {pct(summary['accuracy_flagged'])} "
        f"({summary['flagged_values']} values)",
        f"- Average context sent: {summary['avg_context_chars']} characters; "
        f"contracts sent in full: {pct(summary['share_full_text'])}",
        f"- Failed extractions: {summary['failed_extractions']}",
        f"- {usage_line(meta['usage'], meta['prices_known'])}",
        "",
    ]
    return "\n".join(lines)


def agent_markdown(summary: dict, rows: list[dict], meta: dict) -> str:
    header = [
        f"Model: {meta['model']}",
        f"Corpus: {meta['contracts']} CUAD contracts; registry: temporary copy seeded from "
        f"the CUAD gold labels; today fixed to {meta['as_of']}",
        f"Questions: {len(rows)} (evaluation/questions.jsonl)",
    ]
    if meta.get("stopped_early"):
        header.append(
            f"Stopped early (daily token cap or Ctrl+C): {len(rows)} of "
            f"{meta['planned_questions']} questions done"
        )
    lines = report_header("Agent evaluation", meta, header)
    lines += [
        "| Id | Category | Answer | Tools | Tools called | Error |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | {row['category']} | {'ok' if row['answer_correct'] else 'FAIL'} | "
            f"{'ok' if row['tools_correct'] else 'FAIL'} | {', '.join(row['tools_called']) or '-'} "
            f"| {row['error'] or ''} |"
        )
    lines += [
        "",
        "| Category | Questions | Answer correct | Right tools | Both |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = [*summary["per_category"].items(), ("**Overall**", summary["overall"])]
    for name, s in groups:
        lines.append(
            f"| {name} | {s['questions']} | {pct(s['answer_accuracy'])} | "
            f"{pct(s['tools_accuracy'])} | {pct(s['both_correct'])} |"
        )
    lines += [
        "",
        f"- Average tool calls per question: {summary['avg_tool_calls']}",
        f"- Errors: {summary['errors']} (of which unexpected write requests: "
        f"{summary['unexpected_write_requests']})",
        f"- {usage_line(meta['usage'], meta['prices_known'])}",
        "",
    ]
    return "\n".join(lines)


def save_results(name: str, data: dict, markdown: str, results_dir: Path = RESULTS_DIR) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    (results_dir / f"{name}.json").write_text(json_text + "\n", encoding="utf-8")
    (results_dir / f"{name}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved {results_dir / name}.json and {name}.md")


# --- Command line ------------------------------------------------------------------


def confirm_spending(part: str, estimate: str, yes: bool, command: str) -> None:
    """Print a cost warning; stop the program unless the user passed --yes."""
    settings = get_settings()
    print(f"WARNING: the {part} evaluation calls the LLM ({settings.model_label}) and costs money.")
    print(f"  Estimate: {estimate}.")
    print(f"  Daily token cap (MAX_DAILY_TOKENS): {settings.max_daily_tokens:,} tokens.")
    if not yes:
        sys.exit(f"Not run. Add --yes to confirm: {command} --yes")


def make_model() -> BaseChatModel:
    try:
        return get_chat_model()
    except RuntimeError as error:  # missing API keys
        sys.exit(f"Cannot create the chat model: {error}")


def open_index() -> ClauseIndex:
    index = ClauseIndex(get_settings().chroma_dir)
    if index.count() == 0:
        sys.exit("The vector index is empty: run `uv run python scripts/ingest.py` first.")
    return index


def retrieval_part(command: str) -> None:
    index = open_index()
    rows = run_retrieval_eval(index, load_gold())
    summary = ev.retrieval_summary(rows)
    manifest = load_manifest()
    meta = {
        "date": date.today().isoformat(),
        "command": command,
        "embedding_model": EMBEDDING_LABEL,
        "contracts": len(manifest),
        "chunks": index.count(),
        "k": RETRIEVAL_K,
        "preamble_chars": PREAMBLE_CHARS,
        "contracts_sent_in_full": sum(
            1 for info in manifest.values() if info.n_chars <= MAX_CONTEXT_CHARS
        ),
    }
    data = {"meta": meta, "summary": summary, "rows": rows}
    save_results("retrieval", data, retrieval_markdown(summary, meta))


def extraction_part(n: int, yes: bool, command: str) -> None:
    gold = load_gold()
    contract_ids = sorted(gold)[:n]
    confirm_spending(
        "extraction",
        f"{len(contract_ids)} LLM calls (one per contract), up to about 6 000 tokens each",
        yes,
        command,
    )
    settings = get_settings()
    model, index = make_model(), open_index()
    before = summarize_usage(settings.usage_log_path)
    rows = run_extraction_eval(contract_ids, index, model, gold)
    if not rows:  # stopped before the first contract: keep the previous results
        sys.exit("Nothing was evaluated: no results written.")
    usage = ev.usage_delta(before, summarize_usage(settings.usage_log_path))
    summary = ev.extraction_summary(rows)
    meta = {
        "date": date.today().isoformat(),
        "command": command,
        "model": settings.model_label,
        "corpus_contracts": len(load_manifest()),
        "first_id": rows[0]["contract_id"],
        "last_id": rows[-1]["contract_id"],
        "planned_contracts": len(contract_ids),
        "stopped_early": len(rows) < len(contract_ids),
        "usage": usage,
        "prices_known": get_usage_tracker().prices is not None,
    }
    data = {"meta": meta, "summary": summary, "rows": rows}
    save_results("extraction", data, extraction_markdown(summary, meta))


def rescore_part(results_dir: Path = RESULTS_DIR) -> None:
    """Score <results_dir>/extraction.json again with the current rules (free, no LLM)."""
    path = results_dir / "extraction.json"
    if not path.exists():
        sys.exit(f"{path} not found: run the extraction evaluation first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = rescore_rows(data["rows"], load_gold())
    summary = ev.extraction_summary(rows)
    # Keep the metadata of the paid run (date, model, command, tokens and cost).
    meta = data["meta"] | {"rescored_on": date.today().isoformat()}
    data = {"meta": meta, "summary": summary, "rows": rows}
    save_results("extraction", data, extraction_markdown(summary, meta), results_dir)


def agent_part(yes: bool, command: str) -> None:
    questions = load_questions()
    confirm_spending(
        "agent",
        f"{len(questions)} questions, usually 2 to 4 LLM calls each (a few thousand tokens per "
        "call: system prompt, tool descriptions and tool results)",
        yes,
        command,
    )
    settings = get_settings()
    model, index = make_model(), open_index()
    gold = load_gold()
    services = Services(index, seeded_registry(gold))
    before = summarize_usage(settings.usage_log_path)
    rows = run_agent_eval(questions, model, services)
    if not rows:  # stopped before the first question: keep the previous results
        sys.exit("Nothing was evaluated: no results written.")
    usage = ev.usage_delta(before, summarize_usage(settings.usage_log_path))
    summary = ev.agent_summary(rows)
    meta = {
        "date": date.today().isoformat(),
        "command": command,
        "model": settings.model_label,
        "contracts": len(load_manifest()),
        "as_of": AGENT_EVAL_DATE.isoformat(),
        "planned_questions": len(questions),
        "stopped_early": len(rows) < len(questions),
        "usage": usage,
        "prices_known": get_usage_tracker().prices is not None,
    }
    data = {"meta": meta, "summary": summary, "rows": rows}
    save_results("agent", data, agent_markdown(summary, rows, meta))


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Evaluate retrieval, extraction and the agent.")
    parser.add_argument("part", choices=["retrieval", "extraction", "agent", "all", "rescore"])
    parser.add_argument("--n", type=int, default=30, help="extraction: number of contracts")
    parser.add_argument("--yes", action="store_true", help="confirm the paid LLM parts")
    args = parser.parse_args(argv)
    command = " ".join(["uv run python evaluation/run_eval.py", *argv])

    if args.part == "rescore":
        rescore_part()
    if args.part in ("retrieval", "all"):
        retrieval_part(command)
    if args.part in ("extraction", "all"):
        extraction_part(args.n, args.yes, command)
    if args.part in ("agent", "all"):
        agent_part(args.yes, command)


if __name__ == "__main__":
    main()
