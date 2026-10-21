"""Token usage logging and a daily budget cap.

A LangChain callback sees every LLM call. Before a call, it refuses to run if
today's token total has already reached `MAX_DAILY_TOKENS`; after a call, it appends
one JSON line to `data/usage.jsonl` (model, tokens, estimated cost).
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# USD per million tokens (input, output), list prices in October 2026: check the
# provider's pricing page before relying on them. Claude: Anthropic first-party prices.
# Azure: looked up by deployment name, Global Standard price; other regions or
# deployment types may differ, so LLM_PRICE_INPUT_PER_MTOK / ..._OUTPUT_... win.
KNOWN_PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-5-mini": (0.25, 2.00),
}


class BudgetExceededError(RuntimeError):
    pass


def _read_log(log_path: Path):
    """Yield the entries of the usage log, skipping blank or truncated lines
    (e.g. a line cut by a crash): a damaged log must not break the app."""
    if not log_path.exists():
        return
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


class UsageTracker(BaseCallbackHandler):
    # Without this flag LangChain would swallow the BudgetExceededError we raise.
    raise_error = True

    def __init__(
        self,
        log_path: Path,
        max_daily_tokens: int,
        model_label: str,
        prices: tuple[float, float] | None = None,
    ) -> None:
        self.log_path = log_path
        self.max_daily_tokens = max_daily_tokens
        self.model_label = model_label
        self.prices = prices
        self._lock = threading.Lock()
        self._day = self._today()
        self._tokens_today = self._read_tokens_for(self._day)

    @staticmethod
    def _today() -> str:
        return datetime.now(UTC).date().isoformat()

    def _read_tokens_for(self, day: str) -> int:
        return sum(
            e["input_tokens"] + e["output_tokens"]
            for e in _read_log(self.log_path)
            if e["at"].startswith(day)
        )

    @property
    def tokens_today(self) -> int:
        with self._lock:
            if self._today() != self._day:  # a new day started: reset the counter
                self._day, self._tokens_today = self._today(), 0
            return self._tokens_today

    def on_chat_model_start(self, serialized: dict, messages: list, **kwargs: Any) -> None:
        if self.tokens_today >= self.max_daily_tokens:
            raise BudgetExceededError(
                f"Daily token budget reached ({self.tokens_today} >= {self.max_daily_tokens}). "
                "Raise MAX_DAILY_TOKENS or try again tomorrow."
            )

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        input_tokens = output_tokens = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if usage:
                    input_tokens += usage.get("input_tokens", 0)
                    output_tokens += usage.get("output_tokens", 0)
        cost = None
        if self.prices:
            cost = round(
                (input_tokens * self.prices[0] + output_tokens * self.prices[1]) / 1_000_000, 6
            )
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": self.model_label,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost,
        }
        with self._lock:
            if self._today() != self._day:
                self._day, self._tokens_today = self._today(), 0
            self._tokens_today += input_tokens + output_tokens
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")


def summarize_usage(log_path: Path) -> dict:
    """Totals per model, for the UI and the evaluation report."""
    totals: dict[str, dict] = {}
    for e in _read_log(log_path):
        t = totals.setdefault(
            e["model"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        t["calls"] += 1
        t["input_tokens"] += e["input_tokens"]
        t["output_tokens"] += e["output_tokens"]
        t["cost_usd"] += e["cost_usd"] or 0.0
    return totals
