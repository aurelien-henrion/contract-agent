"""The contract registry: validated records + an append-only audit log (SQLite).

Only `save_record` writes contract data, and the agent can reach it only through
the human-review step of the graph (see graph.py). Every write is also recorded
in `audit_log` with who validated it and when.

Aggregations ("how many contracts are governed by New York law?") are computed
here in Python, never by the LLM.
"""

import json
import sqlite3
import threading
from datetime import UTC, date, datetime
from pathlib import Path

from contract_agent.calculations import compute_status
from contract_agent.schema import ContractRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS contracts (
    contract_id  TEXT PRIMARY KEY,
    record_json  TEXT NOT NULL,
    validated_by TEXT NOT NULL,
    validated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    contract_id TEXT,
    details     TEXT
);
"""


_STATUSES = {"active", "expired", "not_started", "perpetual", "unknown"}

_BOOLEAN_CLAUSES = {
    "perpetual",
    "auto_renewal",
    "termination_for_convenience",
    "exclusivity",
    "non_compete",
    "cap_on_liability",
    "minimum_commitment",
}


class Registry:
    def __init__(self, path: Path | str) -> None:
        # ":memory:" is accepted for tests.
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by the app's threads (Streamlit sessions, parallel tool
        # calls): every method takes the lock, so statements and transactions never mix.
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- writes -----------------------------------------------------------------

    def save_record(self, record: ContractRecord, validated_by: str, details: dict | None = None):
        """Insert or replace a validated record and log the action, in one transaction."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock, self._conn:  # the transaction commits on success, rolls back on error
            self._conn.execute(
                "INSERT OR REPLACE INTO contracts VALUES (?, ?, ?, ?)",
                (record.contract_id, record.model_dump_json(), validated_by, now),
            )
            self._log(validated_by, "save_record", record.contract_id, details or {}, now)

    def log_event(self, actor: str, action: str, contract_id: str | None, details: dict) -> None:
        """Log an event that is not a write, e.g. a rejected proposal."""
        with self._lock, self._conn:
            self._log(actor, action, contract_id, details)

    def _log(self, actor, action, contract_id, details, at=None) -> None:
        self._conn.execute(
            "INSERT INTO audit_log (at, actor, action, contract_id, details) VALUES (?, ?, ?, ?, ?)",
            (
                at or datetime.now(UTC).isoformat(timespec="seconds"),
                actor,
                action,
                contract_id,
                json.dumps(details, default=str),
            ),
        )

    # --- reads ------------------------------------------------------------------

    def get_record(self, contract_id: str) -> ContractRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM contracts WHERE contract_id = ?", (contract_id,)
            ).fetchone()
        return ContractRecord.model_validate_json(row[0]) if row else None

    def all_records(self) -> list[ContractRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_json FROM contracts ORDER BY contract_id"
            ).fetchall()
        return [ContractRecord.model_validate_json(r[0]) for r in rows]

    def validations(self) -> dict[str, dict]:
        """contract_id -> {"validated_by", "validated_at"} for every validated record."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT contract_id, validated_by, validated_at FROM contracts"
            ).fetchall()
        return {cid: {"validated_by": by, "validated_at": at} for cid, by, at in rows}

    def audit_log(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT at, actor, action, contract_id, details FROM audit_log "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        keys = ("at", "actor", "action", "contract_id", "details")
        return [dict(zip(keys, r, strict=True)) for r in rows]

    # --- deterministic queries ----------------------------------------------------

    def query(
        self,
        as_of: date,
        governing_law: str | None = None,
        auto_renewal: bool | None = None,
        status: str | None = None,
        notice_deadline_within_days: int | None = None,
        has_clause: str | None = None,
    ) -> dict:
        """Filter validated contracts and count them. Every filter is optional.

        * governing_law: case-insensitive substring match ("york" matches "New York");
        * status: "active", "expired", "not_started", "perpetual" or "unknown"
          (computed on `as_of`; case-insensitive, any other value raises ValueError);
        * notice_deadline_within_days: non-renewal notice due between `as_of` and N days later;
        * has_clause: one of the boolean fields, e.g. "non_compete" or "exclusivity".
        """
        if status is not None:
            status = status.strip().lower()
            if status not in _STATUSES:
                raise ValueError(f"status must be one of {sorted(_STATUSES)}")
        if has_clause is not None and has_clause not in _BOOLEAN_CLAUSES:
            raise ValueError(f"has_clause must be one of {sorted(_BOOLEAN_CLAUSES)}")
        matches = []
        for record in self.all_records():
            st = compute_status(record, as_of)
            if governing_law and governing_law.lower() not in (record.governing_law or "").lower():
                continue
            if auto_renewal is not None and record.auto_renewal != auto_renewal:
                continue
            if status and st.status != status:
                continue
            if notice_deadline_within_days is not None and not (
                st.days_until_notice_deadline is not None
                and 0 <= st.days_until_notice_deadline <= notice_deadline_within_days
            ):
                continue
            if has_clause and not getattr(record, has_clause):
                continue
            matches.append(
                {
                    "contract_id": record.contract_id,
                    "document_name": record.document_name,
                    "governing_law": record.governing_law,
                    "status": st.status,
                    "current_term_end": st.to_dict()["current_term_end"],
                    "notice_deadline": st.to_dict()["notice_deadline"],
                }
            )
        return {"as_of": as_of.isoformat(), "count": len(matches), "contracts": matches}
