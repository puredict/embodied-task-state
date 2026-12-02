"""Check arithmetic of the released aggregate tables (not raw-trial replication)."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name: str) -> list[dict[str, str]]:
    with (ROOT / "results" / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    scaling = rows("state_scaling.csv")
    assert len(scaling) == 12
    large = {r["method"]: r for r in scaling if r["commitments"] == "32"}
    assert set(large) == {"cope_semantic", "neutral_typed", "compact_semantic", "fsr_semantic"}
    assert {k: int(v["correct_after_order_insensitive_rescore"]) for k, v in large.items()} == {
        "cope_semantic": 36, "neutral_typed": 34, "compact_semantic": 33, "fsr_semantic": 8,
    }
    cope = int(large["cope_semantic"]["completion_tokens"])
    fsr = int(large["fsr_semantic"]["completion_tokens"])
    reduction = 100 * (fsr - cope) / fsr
    assert cope == 6891 and fsr == 191787 and 96.3 < reduction < 96.5

    routing = rows("routing_comparisons.csv")
    assert len(routing) == 10
    positives = [r for r in routing if r["positive_signal"] == "True"]
    assert len(positives) == 4
    gains = sorted(round(100 * float(r["difference"]), 2) for r in positives)
    assert gains == [6.67, 7.17, 10.25, 11.5]
    print(f"State scaling: {reduction:.2f}% fewer aggregate completion tokens at 32 commitments")
    print(f"Prospective routing: {len(positives)} positive comparisons; gains {gains} pp")
    print("Aggregate arithmetic verified; raw provider calls and sealed-label analyses not rerun.")


if __name__ == "__main__":
    main()
