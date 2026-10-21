"""Shared pytest fixtures.

Everything here is hermetic: an in-memory SQLite registry, an in-memory Chroma
index with a deterministic offline embedding function, and a fixed "today".
No network, no API key, no file outside pytest's temporary directories.
"""

import uuid
from datetime import date

import pytest
from fakes import HashingEmbeddingFunction

from contract_agent.registry import Registry
from contract_agent.tools import Services
from contract_agent.vector_store import ClauseIndex

# A fixed "today" so that every date computation in the tests is reproducible.
TODAY = date(2026, 10, 20)


@pytest.fixture
def index() -> ClauseIndex:
    """An empty in-memory clause index.

    Chroma's in-memory clients share one database inside a Python process, so
    each test gets its own collection name to stay isolated from the others.
    """
    return ClauseIndex(None, HashingEmbeddingFunction(), collection_name=f"test-{uuid.uuid4().hex}")


@pytest.fixture
def registry():
    """An empty in-memory registry, closed at the end of the test."""
    reg = Registry(":memory:")
    yield reg
    reg.close()


@pytest.fixture
def services(index, registry) -> Services:
    return Services(index=index, registry=registry)
