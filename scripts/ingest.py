"""Index every contract of the corpus in the Chroma vector store.

Usage:  uv run python scripts/ingest.py

The first run downloads the embedding model (~80 MB, all-MiniLM-L6-v2 ONNX)
into ~/.cache/chroma. Indexing 60 contracts takes about a minute on a laptop CPU.
"""

import time

from contract_agent.config import get_settings
from contract_agent.corpus import load_contract_text, load_manifest
from contract_agent.vector_store import ClauseIndex


def main() -> None:
    settings = get_settings()
    index = ClauseIndex(settings.chroma_dir)
    started = time.perf_counter()
    total = 0
    for contract_id in load_manifest():
        total += index.index_contract(contract_id, load_contract_text(contract_id))
    elapsed = time.perf_counter() - started
    print(f"Indexed {total} chunks from {len(load_manifest())} contracts in {elapsed:.0f}s")
    print(f"Index stored in {settings.chroma_dir} ({index.count()} chunks)")


if __name__ == "__main__":
    main()
