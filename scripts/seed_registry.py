"""Fill the registry with records built from the CUAD gold labels.

This simulates contracts already validated by a human, so that the demo and the
agent evaluation have data to query (counts, deadlines) without paying for 60
LLM extractions. Seeded records are marked `validated_by = "cuad-gold-seed"` in
the audit log, so they can never be confused with real reviews.

Usage:  uv run python scripts/seed_registry.py [--only C001,C002]
"""

import argparse

from contract_agent.config import get_settings
from contract_agent.cuad_gold import gold_to_record, load_gold
from contract_agent.registry import Registry

SEED_ACTOR = "cuad-gold-seed"


def seed(registry: Registry, only: set[str] | None = None) -> int:
    count = 0
    for contract_id, item in load_gold().items():
        if only and contract_id not in only:
            continue
        registry.save_record(gold_to_record(item), validated_by=SEED_ACTOR)
        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated contract ids")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None
    registry = Registry(get_settings().registry_path)
    print(f"Seeded {seed(registry, only)} records into {get_settings().registry_path}")
