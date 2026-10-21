"""Deterministic contract logic: durations, term ends, renewals, notice deadlines.

None of this is delegated to the LLM. Date arithmetic and counting are exactly
the kind of tasks where language models make silent mistakes, while ten lines of
Python are exact, testable and free.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime

from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta

from contract_agent.schema import ContractRecord

# "<number> <unit>", e.g. "90 days" or "sixty (60) days". The look-behind refuses a
# number that is part of a decimal, a fraction or a thousands group ("1.5 years").
_DURATION_RE = re.compile(r"(?<![\d.,/])(\d+)\s*\)?\s*(day|week|month|year)s?\b", re.IGNORECASE)


@dataclass(frozen=True)
class Duration:
    """A contract duration such as '90 days' or '5 years'."""

    amount: int
    unit: str  # "days", "months" or "years"

    def as_relativedelta(self) -> relativedelta:
        return relativedelta(**{self.unit: self.amount})

    def approx_days(self) -> float:
        """Approximate size in days, only used to compare durations.

        A month counts as 365/12 days, so '12 months' and '1 year' are equal.
        """
        return self.amount * {"days": 1, "months": 365 / 12, "years": 365}[self.unit]

    def __str__(self) -> str:
        unit = self.unit if self.amount != 1 else self.unit[:-1]
        return f"{self.amount} {unit}"


def parse_duration(text: str | None) -> Duration | None:
    """Parse '90 days', 'successive 1 year', 'sixty (60) days' -> Duration.

    Returns None (so the field goes to `to_verify`) when there is no number + unit
    ('perpetual'), when the number is not a whole number ('1.5 years', '1,000 days'),
    or when there are several durations ('1 year and 6 months'): better to ask a
    human than to compute deadlines from a misread value. Weeks become days.
    """
    if not text:
        return None
    matches = _DURATION_RE.findall(text)
    if len(matches) != 1 or re.search(r"\d[.,/]\d", text):
        return None
    amount, unit = int(matches[0][0]), matches[0][1].lower()
    if unit == "week":
        return Duration(amount * 7, "days")
    return Duration(amount, unit + "s")


def parse_date(text: str | None) -> date | None:
    """Parse an ISO date ('2020-03-20'); tolerate other common formats. None if invalid.

    Partial dates ('March 2020', '2020') are refused (None): dateutil would silently
    fill the missing day or month from today's date.
    """
    if not text:
        return None
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        pass
    try:
        # dateutil fills any missing part from `default`: with two different defaults,
        # a complete date gives the same result twice, a partial one does not.
        first = date_parser.parse(text, dayfirst=False, default=datetime(2000, 1, 1))
        second = date_parser.parse(text, dayfirst=False, default=datetime(2001, 2, 2))
    except (ValueError, OverflowError):
        return None
    return first.date() if first == second else None


def initial_term_end(record: ContractRecord) -> date | None:
    """End of the initial term: the explicit expiration date, else start + initial term."""
    if record.perpetual:
        return None
    if record.expiration_date:
        return record.expiration_date
    start = record.effective_date or record.agreement_date
    term = parse_duration(record.initial_term)
    if start and term:
        return start + term.as_relativedelta()
    return None


@dataclass(frozen=True)
class ContractStatus:
    """Deterministic status of a contract on a given day."""

    as_of: date
    status: str  # "active", "expired", "not_started", "perpetual" or "unknown"
    current_term_end: date | None
    notice_deadline: date | None  # last day to send a non-renewal notice
    days_until_notice_deadline: int | None
    renewals_so_far: int
    explanation: str

    def to_dict(self) -> dict:
        return {
            "as_of": self.as_of.isoformat(),
            "status": self.status,
            "current_term_end": self.current_term_end.isoformat()
            if self.current_term_end
            else None,
            "notice_deadline": self.notice_deadline.isoformat() if self.notice_deadline else None,
            "days_until_notice_deadline": self.days_until_notice_deadline,
            "renewals_so_far": self.renewals_so_far,
            "explanation": self.explanation,
        }


# Safety net against absurd data (e.g. a 1-day renewal term on a 1990 contract).
_MAX_RENEWALS = 100_000


def compute_status(record: ContractRecord, as_of: date) -> ContractStatus:
    """Where does this contract stand on `as_of`?

    Rules:
    * a contract whose start date is after `as_of` has not started yet;
    * perpetual contracts never end;
    * if the initial term is still running, it is the current term;
    * if it has passed and the contract auto-renews, add renewal terms until we
      reach the term that contains `as_of` (unknown if the renewal term is missing);
    * otherwise the contract has expired.
    The notice deadline is the last day to stop the next renewal: the current term
    end minus the notice period, or, if that day has passed, the same for the next term.
    """
    start = record.effective_date or record.agreement_date
    if start and as_of < start:
        return ContractStatus(
            as_of, "not_started", None, None, None, 0, f"Starts on {start.isoformat()}."
        )
    if record.perpetual:
        return ContractStatus(as_of, "perpetual", None, None, None, 0, "No fixed end date.")

    term_end = initial_term_end(record)
    if term_end is None:
        return ContractStatus(
            as_of,
            "unknown",
            None,
            None,
            None,
            0,
            "Missing start date or term length: cannot compute the end date.",
        )

    renewals = 0
    renewal = parse_duration(record.renewal_term)
    if term_end < as_of and record.auto_renewal:
        if renewal is None:
            return ContractStatus(
                as_of,
                "unknown",
                None,
                None,
                None,
                0,
                f"Initial term ended on {term_end.isoformat()}; the contract auto-renews but "
                "the renewal term is unknown.",
            )
        initial_end = term_end
        while term_end < as_of and renewals < _MAX_RENEWALS:
            renewals += 1
            # Add N renewal terms to the initial end, rather than one term at a time,
            # so that monthly renewals do not drift (Jan 31 -> Feb 28 -> Mar 28...).
            term_end = initial_end + relativedelta(**{renewal.unit: renewal.amount * renewals})
        if term_end < as_of:
            return ContractStatus(
                as_of, "unknown", None, None, None, renewals, "Too many renewals to compute."
            )

    if term_end < as_of:
        return ContractStatus(
            as_of,
            "expired",
            term_end,
            None,
            None,
            renewals,
            f"Term ended on {term_end.isoformat()} and the contract does not auto-renew.",
        )

    explanation = f"Current term ends on {term_end.isoformat()}"
    if renewals:
        explanation += f" after {renewals} automatic renewal(s) of {renewal}"

    notice = parse_duration(record.notice_period_to_terminate_renewal)
    deadline = None
    if notice and record.auto_renewal:
        deadline = term_end - notice.as_relativedelta()
        stopped_term = "the renewal"
        if deadline < as_of and renewal:
            # Too late to stop the coming renewal: the next useful deadline is the
            # one for the following term.
            next_end = initial_term_end(record) + relativedelta(
                **{renewal.unit: renewal.amount * (renewals + 1)}
            )
            deadline = next_end - notice.as_relativedelta()
            stopped_term = f"the renewal after {next_end.isoformat()}"
        explanation += (
            f"; to stop {stopped_term}, notice ({notice}) must be sent by {deadline.isoformat()}"
        )
    days_left = (deadline - as_of).days if deadline else None
    if days_left is not None and days_left < 0:
        explanation += " (that deadline has already passed)"
    return ContractStatus(
        as_of, "active", term_end, deadline, days_left, renewals, explanation + "."
    )
