"""Simple hallucination analysis for CodeProbe evaluation results."""

from __future__ import annotations

import csv
from pathlib import Path


def detect_hallucination(row: dict[str, str]) -> bool:
    """Flag a generated solution that fails evaluation."""

    stage = row.get("stage", "").strip().lower()

    return stage in {
        "compile_failed",
        "run_failed",
    }


def load_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    path = Path("results/baseline_zero_shot_detailed.csv")

    rows = load_results(path)

    flagged = sum(detect_hallucination(row) for row in rows)

    print("CodeProbe Hallucination Analysis")
    print("--------------------------------")
    print(f"Total samples: {len(rows)}")
    print(f"Potential hallucinations: {flagged}")
    print(
        f"Potential hallucination rate: "
        f"{flagged / len(rows):.2%}" if rows else
        "Potential hallucination rate: 0.00%"
    )


if __name__ == "__main__":
    main()