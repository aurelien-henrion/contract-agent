"""Semantic search over contract clauses with Chroma.

How it works, in three steps:
1. each contract is cut into overlapping chunks (`corpus.chunk_text`);
2. an embedding model turns every chunk into a vector (384 numbers) that encodes
   its meaning; Chroma stores the vectors on disk with their metadata;
3. a question is embedded the same way, and Chroma returns the chunks whose
   vectors are closest to it (cosine similarity), optionally filtered on one
   contract with a metadata `where` clause.

The embedding model is Chroma's default (all-MiniLM-L6-v2 in ONNX format). It
runs locally on CPU: no API key, no cost, and the same results every time.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from contract_agent.corpus import chunk_text

COLLECTION_NAME = "cuad_clauses"


@dataclass(frozen=True)
class SearchHit:
    contract_id: str
    chunk_index: int
    start: int
    end: int
    text: str
    score: float  # cosine similarity in [-1, 1]; higher is closer

    def to_dict(self, max_chars: int | None = None) -> dict:
        data = asdict(self)
        if max_chars is not None and len(self.text) > max_chars:
            data["text"] = self.text[:max_chars] + "..."
        data["score"] = round(self.score, 3)
        return data


class ClauseIndex:
    """Thin wrapper around a Chroma collection of contract chunks."""

    def __init__(
        self,
        path: Path | None,
        embedding_function: EmbeddingFunction | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        settings = ChromaSettings(anonymized_telemetry=False)
        # path=None gives an in-memory index (used by the tests). Chroma shares one
        # in-memory database per process: use a distinct collection_name per index.
        if path is None:
            self._client = chromadb.EphemeralClient(settings=settings)
        else:
            self._client = chromadb.PersistentClient(path=str(path), settings=settings)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function or DefaultEmbeddingFunction(),
            configuration={"hnsw": {"space": "cosine"}},
        )

    def count(self) -> int:
        return self._collection.count()

    def indexed_contract_ids(self) -> set[str]:
        metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        return {m["contract_id"] for m in metadatas}

    def index_contract(self, contract_id: str, text: str) -> int:
        """(Re)index one contract. Returns the number of chunks stored."""
        self._collection.delete(where={"contract_id": contract_id})
        chunks = chunk_text(text)
        if not chunks:
            return 0
        self._collection.add(
            ids=[f"{contract_id}:{c.index}" for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {"contract_id": contract_id, "chunk_index": c.index, "start": c.start, "end": c.end}
                for c in chunks
            ],
        )
        return len(chunks)

    def search(self, query: str, contract_id: str | None = None, k: int = 5) -> list[SearchHit]:
        """Return the `k` chunks closest to `query`, optionally within one contract."""
        result = self._collection.query(
            query_texts=[query],
            n_results=k,
            where={"contract_id": contract_id} if contract_id else None,
        )
        hits = []
        for doc, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            hits.append(
                SearchHit(
                    contract_id=meta["contract_id"],
                    chunk_index=int(meta["chunk_index"]),
                    start=int(meta["start"]),
                    end=int(meta["end"]),
                    text=doc,
                    # Chroma returns a cosine *distance* (1 - similarity).
                    score=1.0 - float(distance),
                )
            )
        return hits
