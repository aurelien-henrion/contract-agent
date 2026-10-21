"""Build the CUAD subset used by the project (deterministic, re-runnable).

Downloads CUAD v1 from Hugging Face (CC BY 4.0, The Atticus Project) into
data/raw/ (git-ignored), then writes data/cuad_subset/:
* contracts/<id>.txt : full text of each selected contract;
* manifest.csv       : our short id, CUAD title, document name, length;
* gold.jsonl         : CUAD expert answers and clause spans (character offsets),
                       used only by the evaluation;
* ATTRIBUTION.md     : licence and credit.

Selection: contracts of 8 000 to 40 000 characters (to keep LLM costs low),
sampled deterministically by hashing their titles.

Usage:  uv run python scripts/prepare_data.py [--n 60]
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "cuad_subset"
BASE_URL = "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/"
FILES = ["master_clauses.csv", "CUAD_v1.json"]

# Our field -> CUAD answer column in master_clauses.csv (note CUAD's odd "- Answer").
ANSWER_COLUMNS = {
    "document_name": "Document Name-Answer",
    "parties": "Parties-Answer",
    "agreement_date": "Agreement Date-Answer",
    "effective_date": "Effective Date-Answer",
    "expiration_date": "Expiration Date-Answer",
    "renewal_term": "Renewal Term-Answer",
    "notice_period_to_terminate_renewal": "Notice Period To Terminate Renewal- Answer",
    "governing_law": "Governing Law-Answer",
    "termination_for_convenience": "Termination For Convenience-Answer",
    "exclusivity": "Exclusivity-Answer",
    "non_compete": "Non-Compete-Answer",
    "cap_on_liability": "Cap On Liability-Answer",
    "minimum_commitment": "Minimum Commitment-Answer",
}

# CUAD categories whose clause spans we keep for the retrieval evaluation.
SPAN_CATEGORIES = [
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Governing Law",
    "Termination For Convenience",
    "Exclusivity",
    "Non-Compete",
    "Cap On Liability",
    "Minimum Commitment",
]

MIN_CHARS, MAX_CHARS = 8_000, 40_000

ATTRIBUTION = """# Data attribution

The contracts and labels in this folder are a subset of the **Contract Understanding
Atticus Dataset (CUAD) v1**, created by [The Atticus Project](https://www.atticusprojectai.org/cuad)
and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset
> for Legal Contract Review*. NeurIPS Datasets and Benchmarks.

Changes made: selection of {n} contracts of {min_chars}-{max_chars} characters, renamed with short
ids (see `manifest.csv`), and extraction of the answers of {n_fields} label categories, and of the
clause spans of {n_spans} of them, into `gold.jsonl`. The underlying contracts are public filings
from the SEC EDGAR system; the Atticus Project makes no representation about their licence status.
"""


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW / name
        if not target.exists():
            print(f"Downloading {name}...")
            with urllib.request.urlopen(BASE_URL + name) as r, open(target, "wb") as f:
                shutil.copyfileobj(r, f)


def title_key(title: str) -> str:
    """CSV file names and JSON titles differ slightly (spaces, quotes): compare loosely."""
    return re.sub(r"[^a-z0-9]", "", title.lower().removesuffix(".pdf"))


def main(n: int) -> None:
    download()
    with open(RAW / "master_clauses.csv", encoding="utf-8", newline="") as f:
        rows = {title_key(r["Filename"]): r for r in csv.DictReader(f)}
    data = json.loads((RAW / "CUAD_v1.json").read_text(encoding="utf-8"))["data"]

    candidates = []
    for doc in data:
        context = doc["paragraphs"][0]["context"]
        row = rows.get(title_key(doc["title"]))
        if row and MIN_CHARS <= len(context) <= MAX_CHARS:
            candidates.append((doc, row))
    print(f"{len(candidates)} contracts between {MIN_CHARS} and {MAX_CHARS} characters")

    # Deterministic "random" sample, then alphabetical order for readable ids.
    candidates.sort(key=lambda dr: hashlib.sha256(dr[0]["title"].encode()).hexdigest())
    selected = sorted(candidates[:n], key=lambda dr: dr[0]["title"])

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "contracts").mkdir(parents=True)
    manifest, gold = [], []
    for i, (doc, row) in enumerate(selected, start=1):
        contract_id = f"C{i:03d}"
        context = doc["paragraphs"][0]["context"]
        (OUT / "contracts" / f"{contract_id}.txt").write_text(context, encoding="utf-8")

        spans = {}
        for qa in doc["paragraphs"][0]["qas"]:
            category = qa["id"].split("__")[-1]
            if category in SPAN_CATEGORIES and qa["answers"]:
                spans[category] = sorted(
                    {(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]}
                )
        manifest.append(
            {
                "contract_id": contract_id,
                "cuad_title": doc["title"],
                "document_name": row["Document Name-Answer"].strip(),
                "n_chars": len(context),
            }
        )
        gold.append(
            {
                "contract_id": contract_id,
                "cuad_title": doc["title"],
                "answers": {f: row[col].strip() for f, col in ANSWER_COLUMNS.items()},
                "spans": spans,
            }
        )

    with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    with open(OUT / "gold.jsonl", "w", encoding="utf-8") as f:
        for item in gold:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (OUT / "ATTRIBUTION.md").write_text(
        ATTRIBUTION.format(
            n=len(selected),
            min_chars=MIN_CHARS,
            max_chars=MAX_CHARS,
            n_fields=len(ANSWER_COLUMNS),
            n_spans=len(SPAN_CATEGORIES),
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} contracts to {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=60, help="number of contracts to keep")
    main(parser.parse_args().n)
