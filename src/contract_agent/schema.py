"""Data models.

Two layers on purpose:

* `ExtractedFields` is what the LLM must return. It only uses simple JSON types
  (strings, booleans, lists) so that every provider's "structured output" mode
  can enforce it.
* `ContractRecord` is the validated, typed version that the rest of the code
  trusts. Python (not the LLM) builds it: it parses dates and durations, checks
  that quoted evidence really exists in the contract, and flags anything doubtful
  in `to_verify` instead of guessing. The same checks (`extraction.check_record`)
  run again on the record the agent asks to save, before a human reviews it.
"""

from datetime import date

from pydantic import BaseModel, Field

# Business fields we extract. Each one maps to a CUAD category, so it can be
# evaluated against the CUAD gold labels (see evaluation/run_eval.py).
FIELD_NAMES = [
    "document_name",
    "parties",
    "agreement_date",
    "effective_date",
    "expiration_date",
    "initial_term",
    "perpetual",
    "auto_renewal",
    "renewal_term",
    "notice_period_to_terminate_renewal",
    "governing_law",
    "termination_for_convenience",
    "exclusivity",
    "non_compete",
    "cap_on_liability",
    "minimum_commitment",
]


class Evidence(BaseModel):
    """A verbatim quote from the contract that supports one extracted field."""

    field: str = Field(description="Name of the field this quote supports.")
    quote: str = Field(
        description="Exact sentence copied from the contract text (no paraphrase), max 300 chars."
    )


class ExtractedFields(BaseModel):
    """Structured output requested from the LLM for one contract."""

    document_name: str | None = Field(
        description="Title of the agreement, e.g. 'SUPPLY AGREEMENT'."
    )
    parties: list[str] = Field(description="Legal names of the parties that signed the contract.")
    agreement_date: str | None = Field(
        description="Date the contract was signed, as YYYY-MM-DD. null if not stated."
    )
    effective_date: str | None = Field(
        description="Date the contract takes effect, as YYYY-MM-DD. If it starts on signature, "
        "repeat the agreement date. null if not stated."
    )
    expiration_date: str | None = Field(
        description="End date of the initial term ONLY if the text gives an explicit calendar "
        "date, as YYYY-MM-DD. Do not compute dates yourself: use initial_term instead."
    )
    initial_term: str | None = Field(
        description="Length of the initial term if expressed as a duration, normalised as "
        "'<number> <days|months|years>', e.g. '5 years'. null if not stated."
    )
    perpetual: bool = Field(description="True if the contract has no fixed end (perpetual).")
    auto_renewal: bool = Field(
        description="True if the contract renews automatically unless a party gives notice."
    )
    renewal_term: str | None = Field(
        description="Length of each renewal period, normalised as '<number> <days|months|years>'."
    )
    notice_period_to_terminate_renewal: str | None = Field(
        description="Notice a party must give to stop the renewal, normalised as "
        "'<number> <days|months|years>', e.g. '90 days'."
    )
    governing_law: str | None = Field(
        description="State or country whose law governs the contract, e.g. 'New York', "
        "'Ontario, Canada'."
    )
    termination_for_convenience: bool = Field(
        description="True if a party may terminate without cause (for convenience)."
    )
    exclusivity: bool = Field(description="True if there is an exclusive dealing commitment.")
    non_compete: bool = Field(description="True if a party is restricted from competing.")
    cap_on_liability: bool = Field(description="True if liability is capped to an amount/limit.")
    minimum_commitment: bool = Field(
        description="True if there is a minimum order, purchase or volume commitment."
    )
    evidence: list[Evidence] = Field(
        description="One verbatim quote per non-empty field (dates, terms, law, true booleans)."
    )
    uncertain_fields: list[str] = Field(
        description="Names of fields you are not sure about. Prefer null + listing the field "
        "here over guessing."
    )


class ContractRecord(BaseModel):
    """Validated contract data, built by Python from `ExtractedFields`."""

    contract_id: str
    document_name: str | None = None
    parties: list[str] = []
    agreement_date: date | None = None
    effective_date: date | None = None
    expiration_date: date | None = None
    initial_term: str | None = None
    perpetual: bool = False
    auto_renewal: bool = False
    renewal_term: str | None = None
    notice_period_to_terminate_renewal: str | None = None
    governing_law: str | None = None
    termination_for_convenience: bool = False
    exclusivity: bool = False
    non_compete: bool = False
    cap_on_liability: bool = False
    minimum_commitment: bool = False
    evidence: list[Evidence] = []
    # Fields a human must double-check (LLM doubt, unparsable value, quote not found...).
    to_verify: list[str] = []
