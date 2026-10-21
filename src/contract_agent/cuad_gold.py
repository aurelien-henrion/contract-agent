"""Reading and normalising the CUAD gold labels (`data/cuad_subset/gold.jsonl`).

CUAD answers are written by law students and reviewed by attorneys, in a compact
format: dates as m/d/yy ("1/13/05"), partly unknown dates as "[]/[]/2020",
durations as "successive 1 year", yes/no categories as "Yes"/"No", parties as
'NAME ("Alias"); OTHER NAME ("Alias")'. This module turns them into Python
values that can be compared with our extractions.
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

from contract_agent.calculations import parse_duration
from contract_agent.config import CORPUS_DIR
from contract_agent.schema import ContractRecord


@dataclass(frozen=True)
class GoldDate:
    """A gold date; `day` is None when CUAD only gives the year ('[]/[]/2020')."""

    year: int
    day: date | None


@lru_cache
def load_gold(corpus_dir: Path = CORPUS_DIR) -> dict[str, dict]:
    with open(corpus_dir / "gold.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    return {item["contract_id"]: item for item in items}


def _year(text: str) -> int | None:
    if not text.isdigit():
        return None
    year = int(text)
    if len(text) == 2:  # CUAD contracts date from 1990 to 2020
        year += 2000 if year <= 30 else 1900
    return year


def parse_gold_date(text: str) -> GoldDate | None:
    """'1/13/05' -> 2005-01-13; '[]/[]/2020' -> year 2020 only; '' -> None."""
    match = re.fullmatch(r"\s*(\[\]|\d{1,2})/(\[\]|\d{1,2})/(\[\]|\d{2,4})\s*", text or "")
    if not match:
        return None
    month, day, year = match.groups()
    full_year = _year(year)
    if full_year is None:
        return None
    if month.isdigit() and day.isdigit():
        try:
            return GoldDate(full_year, date(full_year, int(month), int(day)))
        except ValueError:
            return GoldDate(full_year, None)
    return GoldDate(full_year, None)


def parse_gold_bool(text: str) -> bool:
    return text.strip().lower() == "yes"


def is_perpetual(text: str) -> bool:
    return text.strip().lower() == "perpetual"


def parse_gold_parties(text: str) -> list[str]:
    """'TOM WATSON ("CONSULTANT"); ADAMS GOLF, LTD. ("ADAMS GOLF")' -> two names.

    CUAD separates the parties with ';' and follows each name with its alias. Rules
    (each one needed by at least one of the 60 contracts):
    * split on ';' only outside square brackets: '[Confidentiality; Non-competition]'
      is a note, not two parties (C048);
    * a name stops where its alias starts: at the first quote, and at the parenthesis
      that opens it. 'Acme Ltd ("Acme"), solely for purposes of...' gives 'Acme Ltd',
      and an alias never closed, '(hereinafter referred to as the "Parties"', gives
      nothing (C026);
    * a parenthesis without quotes at the end is an alias too, '(MICOA)', but one
      inside a name is kept: 'Rise (Tianjin) Education Co.';
    * a part that only joins aliases defined earlier, 'Company and Consultant
      (collectively the "Parties")', names the group, not a new party (C017);
    * redacted names such as '[*]' or '_____' are skipped.
    """
    text = text or ""
    aliases = {alias.strip(" ,.").lower() for alias in re.findall(r"[\"“]([^\"“”]*)[\"”]", text)}
    names = []
    for part in re.split(r";(?![^\[]*\])", text):
        name = re.split(r"[\"“”]", part)[0]  # the text before the first quote...
        name = re.sub(r"\([^()]*$", "", name)  # ...and before the '(' that opens the alias
        while (shorter := re.sub(r"\s*\([^()]*\)[\s,.]*$", "", name)) != name:
            name = shorter
        name = re.sub(r"\s+", " ", name).strip(" ,.")
        if name.startswith("(") and ")" not in name:  # '(DGT Corp.' (C028)
            name = name[1:]
        pieces = re.split(r"\s+and\s+", name)
        if len(pieces) > 1 and all(piece.lower() in aliases for piece in pieces):
            continue
        if re.search(r"[A-Za-z0-9]", name):
            names.append(name)
    return names


# Contracts whose CUAD "Renewal Term" is NOT an automatic renewal, because renewing
# needs a party's decision (hand-checked against the clause text):
NOT_AUTOMATIC_RENEWAL = {
    "C041",  # "shall renew for successive 1-year periods ... if agreed by both parties in writing"
    "C059",  # "The Company may renew this Agreement ... by providing a written notice"
}


def gold_auto_renewal(contract_id: str, renewal_text: str) -> bool:
    """CUAD has no 'auto renewal' answer: we derive it from the renewal term.

    True when CUAD gives a renewal term that is not 'perpetual', except for the
    contracts of NOT_AUTOMATIC_RENEWAL. A renewal that is automatic under a condition
    (C005: "provided WPT receives payments...") counts as automatic.
    """
    return (
        bool(renewal_text.strip())
        and not is_perpetual(renewal_text)
        and contract_id not in NOT_AUTOMATIC_RENEWAL
    )


def gold_to_record(item: dict) -> ContractRecord:
    """Build a ContractRecord from CUAD gold answers.

    Used to seed the registry for the demo and the agent evaluation, as if a
    human had validated the contracts. Unparsable or partial answers go to
    `to_verify`, exactly like for an LLM extraction.
    """
    a = item["answers"]
    to_verify = []

    def full_date(field: str) -> date | None:
        gold = parse_gold_date(a[field])
        if a[field] and (gold is None or gold.day is None) and not is_perpetual(a[field]):
            to_verify.append(field)
        return gold.day if gold else None

    renewal = parse_duration(a["renewal_term"])
    notice = parse_duration(a["notice_period_to_terminate_renewal"])
    return ContractRecord(
        contract_id=item["contract_id"],
        document_name=a["document_name"] or None,
        parties=parse_gold_parties(a["parties"]),
        agreement_date=full_date("agreement_date"),
        effective_date=full_date("effective_date"),
        expiration_date=full_date("expiration_date"),
        perpetual=is_perpetual(a["expiration_date"]),
        auto_renewal=gold_auto_renewal(item["contract_id"], a["renewal_term"]),
        renewal_term=str(renewal) if renewal else None,
        notice_period_to_terminate_renewal=str(notice) if notice else None,
        governing_law=a["governing_law"] or None,
        termination_for_convenience=parse_gold_bool(a["termination_for_convenience"]),
        exclusivity=parse_gold_bool(a["exclusivity"]),
        non_compete=parse_gold_bool(a["non_compete"]),
        cap_on_liability=parse_gold_bool(a["cap_on_liability"]),
        minimum_commitment=parse_gold_bool(a["minimum_commitment"]),
        to_verify=sorted(set(to_verify)),
    )
