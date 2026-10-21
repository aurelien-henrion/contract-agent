"""Tests for the Chroma clause index (in-memory, offline hashing embeddings)."""

# Each paragraph is about 1 000 characters, so each one gets (roughly) its own chunk.
PAYMENT = "Payment. The customer shall pay every invoice within thirty days of receipt. " * 13
SECRECY = "Confidentiality. Each party shall keep the secrets of the other party private. " * 13
LAW = "Governing law. This agreement is governed by the laws of the State of Kansas. " * 13
EXIT = "Termination. Either party may terminate this agreement upon written notice. " * 13

CONTRACT_A = "\n\n".join([PAYMENT, SECRECY, LAW, EXIT])
CONTRACT_B = "\n\n".join(
    [
        "Delivery. The supplier shall deliver the goods to the warehouse each week. " * 13,
        "Governing law. This agreement is governed by the laws of the State of Delaware. " * 13,
    ]
)


def test_search_finds_the_right_chunk(index):
    index.index_contract("C001", CONTRACT_A)
    hits = index.search("which state laws govern this agreement", contract_id="C001", k=3)
    assert hits, "at least one hit expected"
    assert "State of Kansas" in hits[0].text
    # Hits are sorted from the closest to the farthest.
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_contract_id_filter(index):
    index.index_contract("C001", CONTRACT_A)
    index.index_contract("C002", CONTRACT_B)
    hits = index.search("governed by the laws of the State", contract_id="C002", k=10)
    assert hits
    assert {hit.contract_id for hit in hits} == {"C002"}
    assert "Delaware" in hits[0].text
    # Without a filter, both contracts can be returned.
    all_hits = index.search("governed by the laws of the State", k=10)
    assert {hit.contract_id for hit in all_hits} == {"C001", "C002"}


def test_reindexing_does_not_duplicate_chunks(index):
    first = index.index_contract("C001", CONTRACT_A)
    index.index_contract("C002", CONTRACT_B)
    total = index.count()
    second = index.index_contract("C001", CONTRACT_A)
    assert second == first
    assert index.count() == total
    assert index.indexed_contract_ids() == {"C001", "C002"}


def test_offsets_round_trip(index):
    index.index_contract("C001", CONTRACT_A)
    for hit in index.search("terminate upon written notice", contract_id="C001", k=10):
        assert CONTRACT_A[hit.start : hit.end] == hit.text


def test_k_larger_than_the_number_of_chunks(index):
    n_chunks = index.index_contract("C001", CONTRACT_A)
    assert len(index.search("payment", contract_id="C001", k=50)) == n_chunks
    assert index.search("payment", contract_id="C999", k=5) == []


def test_empty_text_stores_nothing(index):
    assert index.index_contract("C001", "   ") == 0
    assert index.count() == 0


def test_hit_to_dict_truncates_text_and_rounds_score(index):
    index.index_contract("C001", CONTRACT_A)
    hit = index.search("payment invoice", contract_id="C001", k=1)[0]
    data = hit.to_dict(max_chars=50)
    assert data["text"] == hit.text[:50] + "..."
    assert data["score"] == round(hit.score, 3)
    assert data["contract_id"] == "C001"
