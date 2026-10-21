"""Structured extraction of contract fields: LLM proposal + Python validation.

Pipeline for one contract:
1. build the context: the whole text if it is short enough, otherwise the
   preamble (parties, dates) plus the chunks that semantic search finds for each
   field ("targeted context", which keeps token costs bounded);
2. ask the LLM for an `ExtractedFields` object (structured output);
3. validate in Python (`validate_extraction`): parse dates and durations, check
   that every quote really appears in the contract, apply consistency rules.
   Anything doubtful goes to `to_verify` instead of being guessed. The checks on
   the typed record live in `check_record`, which the human-review step of the
   graph runs again on the record the agent asks to save.
"""

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from contract_agent.calculations import parse_date, parse_duration
from contract_agent.corpus import load_contract_text
from contract_agent.llm import get_chat_model, with_structured_output
from contract_agent.schema import FIELD_NAMES, ContractRecord, Evidence, ExtractedFields
from contract_agent.vector_store import ClauseIndex

# One search query per group of fields. Also reused by the retrieval evaluation.
FIELD_QUERIES = {
    "parties": "this agreement is entered into by and between the parties",
    "dates": "agreement dated as of, effective date of this agreement",
    "term": "term of this agreement, initial term, shall continue in effect until expiration",
    "renewal": "automatically renew for successive periods unless notice of non-renewal",
    "governing_law": "governed by and construed in accordance with the laws of the state",
    "termination_for_convenience": "may terminate this agreement at any time without cause "
    "upon written notice",
    "exclusivity": "exclusive right, exclusively, shall not appoint any other distributor",
    "non_compete": "shall not compete, non-competition, competing products or business",
    "cap_on_liability": "limitation of liability, in no event shall total liability exceed",
    "minimum_commitment": "minimum purchase, minimum order quantity, minimum annual commitment",
}

# Character budget for the context sent to the LLM (about 4 000 tokens).
MAX_CONTEXT_CHARS = 16_000
PREAMBLE_CHARS = 3_000
HITS_PER_QUERY = 2

SYSTEM_PROMPT = """You are a meticulous contract analyst.
Extract the requested fields from the contract text you are given.

Rules:
- Use only the text provided. If a field is not stated, use null (or false for yes/no fields).
- Never compute or infer dates: copy explicit dates as YYYY-MM-DD, and give lengths of time as
  durations such as '5 years' or '90 days'. The application does the date arithmetic.
- For every non-empty field and every true yes/no field, add one evidence item with a quote
  copied verbatim from the text (no paraphrase, no ellipsis, at most 300 characters).
- If you are not sure about a field, still give your best reading but list the field name in
  uncertain_fields. Prefer flagging over guessing.
"""


@dataclass
class ExtractionResult:
    record: ContractRecord
    context_chars: int
    used_full_text: bool


def build_context(contract_id: str, text: str, index: ClauseIndex) -> tuple[str, bool]:
    """Return (context, used_full_text)."""
    if len(text) <= MAX_CONTEXT_CHARS:
        return text, True

    # Collect chunks per query, in priority order, until the budget is spent.
    selected: dict[int, tuple[int, int, str]] = {}  # chunk_index -> (start, end, text)
    budget = MAX_CONTEXT_CHARS - PREAMBLE_CHARS
    for query in FIELD_QUERIES.values():
        for hit in index.search(query, contract_id=contract_id, k=HITS_PER_QUERY):
            if hit.chunk_index in selected or hit.end <= PREAMBLE_CHARS:
                continue  # already selected, or already inside the preamble
            if len(hit.text) > budget:
                continue
            selected[hit.chunk_index] = (hit.start, hit.end, hit.text)
            budget -= len(hit.text)

    parts = [f"[characters 0-{PREAMBLE_CHARS}]\n{text[:PREAMBLE_CHARS]}"]
    for start, end, chunk in sorted(selected.values()):  # keep document order
        parts.append(f"[characters {start}-{end}]\n{chunk}")
    return "\n\n...\n\n".join(parts), False


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace, so quote matching ignores line breaks."""
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_text(quote: str, normalized_text: str) -> bool:
    quote = _normalize(quote).strip(" .\"'“”")
    return len(quote) >= 8 and quote in normalized_text


DURATION_FIELDS = ("initial_term", "renewal_term", "notice_period_to_terminate_renewal")


def check_record(record: ContractRecord, source_text: str) -> ContractRecord:
    """Python checks that every record goes through, after extraction AND at review time.

    The record proposed for saving is retyped by the LLM in its tool call, so we
    cannot trust that it is still the validated extraction: these checks run again
    on exactly what the reviewer will see and approve. Returns a checked copy.
    """
    to_verify = {f for f in record.to_verify if f in FIELD_NAMES}

    # 1. Grounding: keep only quotes that really exist in the contract.
    normalized = _normalize(source_text)
    evidence: list[Evidence] = []
    supported: set[str] = set()
    for item in record.evidence:
        if quote_in_text(item.quote, normalized):
            evidence.append(item)
            supported.add(item.field)
        elif item.field in FIELD_NAMES:
            to_verify.add(item.field)  # quote not found: possible hallucination

    # 2. Every non-empty value (except names) must be backed by a verified quote.
    for name in FIELD_NAMES:
        if name in ("document_name", "parties"):
            continue
        value = getattr(record, name)
        if value not in (None, False, "", []) and name not in supported:
            to_verify.add(name)

    # 3. Durations must be readable by calculations.py, or the dates would be wrong.
    for name in DURATION_FIELDS:
        value = getattr(record, name)
        if value and parse_duration(value) is None:
            to_verify.add(name)

    # 4. Consistency rules.
    if record.auto_renewal and not record.renewal_term:
        to_verify.add("renewal_term")
    if record.perpetual and (record.expiration_date or record.initial_term):
        to_verify.add("perpetual")
    start = record.effective_date or record.agreement_date
    if start and record.expiration_date and record.expiration_date < start:
        to_verify.add("expiration_date")
    if not record.parties:
        to_verify.add("parties")

    return record.model_copy(update={"evidence": evidence, "to_verify": sorted(to_verify)})


def validate_extraction(raw: ExtractedFields, contract_id: str, source_text: str) -> ContractRecord:
    """Turn the LLM proposal into a typed record, flagging anything doubtful."""
    to_verify = {f for f in raw.uncertain_fields if f in FIELD_NAMES}

    # Typed values: dates and durations are parsed by Python, not trusted as text.
    dates = {}
    for name in ("agreement_date", "effective_date", "expiration_date"):
        value = getattr(raw, name)
        dates[name] = parse_date(value)
        if value and dates[name] is None:
            to_verify.add(name)

    durations = {}
    for name in DURATION_FIELDS:
        value = getattr(raw, name)
        parsed = parse_duration(value)
        durations[name] = str(parsed) if parsed else value
        if value and parsed is None:
            to_verify.add(name)

    record = ContractRecord(
        contract_id=contract_id,
        document_name=raw.document_name,
        parties=raw.parties,
        **dates,
        **durations,
        perpetual=raw.perpetual,
        auto_renewal=raw.auto_renewal,
        governing_law=raw.governing_law,
        termination_for_convenience=raw.termination_for_convenience,
        exclusivity=raw.exclusivity,
        non_compete=raw.non_compete,
        cap_on_liability=raw.cap_on_liability,
        minimum_commitment=raw.minimum_commitment,
        evidence=raw.evidence,
        to_verify=sorted(to_verify),
    )
    return check_record(record, source_text)


def extract_contract(
    contract_id: str, index: ClauseIndex, model: BaseChatModel | None = None
) -> ExtractionResult:
    """Run the full extraction pipeline for one contract (one LLM call)."""
    text = load_contract_text(contract_id)
    context, used_full_text = build_context(contract_id, text, index)
    extractor = with_structured_output(model or get_chat_model(), ExtractedFields)
    raw: ExtractedFields = extractor.invoke(
        [
            SystemMessage(SYSTEM_PROMPT),
            HumanMessage(f"Contract id: {contract_id}\n\nContract text:\n\n{context}"),
        ]
    )
    record = validate_extraction(raw, contract_id, text)
    return ExtractionResult(record, len(context), used_full_text)
