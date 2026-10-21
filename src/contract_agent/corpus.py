"""Access to the contract corpus and text chunking.

The corpus is a subset of CUAD shipped in `data/cuad_subset/`:
* `manifest.csv`: one row per contract (our short id, CUAD title, document name);
* `contracts/<contract_id>.txt`: the full contract text;
* `gold.jsonl`: CUAD expert labels, used only by the evaluation.
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from contract_agent.config import CORPUS_DIR


@dataclass(frozen=True)
class ContractInfo:
    contract_id: str
    title: str  # original CUAD file name, e.g. "LIMEENERGYCO_..._DISTRIBUTOR AGREEMENT"
    document_name: str
    n_chars: int


@lru_cache
def load_manifest(corpus_dir: Path = CORPUS_DIR) -> dict[str, ContractInfo]:
    with open(corpus_dir / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        return {
            r["contract_id"]: ContractInfo(
                r["contract_id"], r["cuad_title"], r["document_name"], int(r["n_chars"])
            )
            for r in rows
        }


def load_contract_text(contract_id: str, corpus_dir: Path = CORPUS_DIR) -> str:
    """Return the full text of a contract. Raises KeyError for an unknown id."""
    if contract_id not in load_manifest(corpus_dir):
        raise KeyError(f"Unknown contract_id {contract_id!r}")
    return (corpus_dir / "contracts" / f"{contract_id}.txt").read_text(encoding="utf-8")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # character offsets in the full text, kept so we can cite and evaluate
    end: int
    text: str


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    """Split a contract into overlapping chunks of about `size` characters.

    We cut at a paragraph break, sentence end or space near the target size so a
    clause is rarely split in the middle of a word. The overlap keeps a clause that
    straddles two chunks findable from either side.

    The embedding model (MiniLM) reads at most 256 word pieces and ignores the rest.
    1 200 characters of contract English is usually just under that limit; a few
    dense chunks (about 7%) are cut, and the 200-character overlap with the next
    chunk covers most of what is cut.
    """
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    chunks: list[Chunk] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start + size // 2 : end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut != -1:
                    end = start + size // 2 + cut + len(sep)
                    break
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(len(chunks), start, end, piece))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        # Do not start the next chunk in the middle of a word.
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks
