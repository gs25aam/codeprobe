"""
Compare evaluation arms on identical tasks and report defensible statistics.

Reads the detailed CSVs written by pipelines/run_baseline.py, recomputes pass@k
with the unbiased estimator, and runs a paired significance test between two
arms so a difference is only claimed when the data supports it.

Usage:
    python analysis/compare_strategies.py results_v2
    python analysis/compare_strategies.py results_v2 --baseline base_local --treatment finetune
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k, Chen et al. 2021."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def load_arm(results_dir: Path, strategy: str) -> dict[str, dict[str, int]] | None:
    path = results_dir / f"baseline_{strategy}_detailed.csv"
    if not path.exists():
        return None

    per_task: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "c": 0, "security": 0}
    )

    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            task_id = row["task_id"]
            per_task[task_id]["n"] += 1
            if row["passed"].strip().lower() in {"true", "1"}:
                per_task[task_id]["c"] += 1
            try:
                per_task[task_id]["security"] += int(row["security_warnings"] or 0)
            except ValueError:
                pass

    return dict(per_task)


def summarise(per_task: dict[str, dict[str, int]]) -> dict[str, float]:
    tasks = sorted(per_task)
    p1 = [pass_at_k(per_task[t]["n"], per_task[t]["c"], 1) for t in tasks]
    p5 = [pass_at_k(per_task[t]["n"], per_task[t]["c"], 5) for t in tasks]

    total_n = sum(per_task[t]["n"] for t in tasks)
    total_c = sum(per_task[t]["c"] for t in tasks)
    total_sec = sum(per_task[t]["security"] for t in tasks)

    return {
        "tasks": len(tasks),
        "samples": total_n,
        "correct": total_c,
        "pass_at_1": sum(p1) / len(p1) if p1 else 0.0,
        "pass_at_5": sum(p5) / len(p5) if p5 else 0.0,
        "security_per_sample": total_sec / total_n if total_n else 0.0,
    }


def paired_test(
    baseline: dict[str, dict[str, int]],
    treatment: dict[str, dict[str, int]],
) -> None:
    """
    Wilcoxon signed-rank on per-task pass@1, paired by task.

    Paired because both arms answer the same tasks, so task difficulty is held
    constant and only the strategy varies.
    """
    shared = sorted(set(baseline) & set(treatment))
    if not shared:
        print("  no shared tasks, cannot compare")
        return

    base_scores = [pass_at_k(baseline[t]["n"], baseline[t]["c"], 1) for t in shared]
    treat_scores = [pass_at_k(treatment[t]["n"], treatment[t]["c"], 1) for t in shared]

    diffs = [t - b for t, b in zip(treat_scores, base_scores)]
    non_zero = [d for d in diffs if d != 0]

    print(f"  paired tasks           : {len(shared)}")
    print(f"  tasks improved         : {sum(1 for d in diffs if d > 0)}")
    print(f"  tasks worsened         : {sum(1 for d in diffs if d < 0)}")
    print(f"  tasks unchanged        : {sum(1 for d in diffs if d == 0)}")
    print(f"  mean change in pass@1  : {sum(diffs) / len(diffs):+.3f}")

    if len(non_zero) < 6:
        print()
        print(f"  Only {len(non_zero)} tasks differ. That is too few for a")
        print("  significance test to mean anything. Report the direction of the")
        print("  effect and state that the sample is too small to confirm it.")
        return

    try:
        from scipy.stats import wilcoxon

        statistic, p_value = wilcoxon(treat_scores, base_scores)
        print(f"  Wilcoxon statistic     : {statistic:.4f}")
        print(f"  p-value                : {p_value:.4f}")
        verdict = "significant at p<0.05" if p_value < 0.05 else "NOT significant"
        print(f"  verdict                : {verdict}")
    except Exception as exc:
        print(f"  significance test unavailable: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare evaluation arms")
    parser.add_argument("results_dir", nargs="?", default="results_v2")
    parser.add_argument("--baseline", default="base_local")
    parser.add_argument("--treatment", default="finetune")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    strategies = ["base_local", "finetune", "zero_shot", "rag"]
    loaded: dict[str, dict[str, dict[str, int]]] = {}

    for strategy in strategies:
        arm = load_arm(results_dir, strategy)
        if arm:
            loaded[strategy] = arm

    if not loaded:
        print(f"No detailed CSVs found in {results_dir}")
        return 1

    print("=" * 72)
    print(f"CodeProbe strategy comparison  ({results_dir})")
    print("=" * 72)
    print()
    print(f"{'strategy':<14}{'tasks':>6}{'samples':>9}{'correct':>9}"
          f"{'pass@1':>9}{'pass@5':>9}{'sec/sample':>12}")
    print("-" * 72)

    for strategy, arm in loaded.items():
        s = summarise(arm)
        print(f"{strategy:<14}{s['tasks']:>6}{s['samples']:>9}{s['correct']:>9}"
              f"{s['pass_at_1']:>9.3f}{s['pass_at_5']:>9.3f}"
              f"{s['security_per_sample']:>12.2f}")

    print()

    if args.baseline in loaded and args.treatment in loaded:
        print("=" * 72)
        print(f"Paired comparison: {args.treatment} vs {args.baseline}")
        print("=" * 72)
        paired_test(loaded[args.baseline], loaded[args.treatment])

    print()
    print("pass@k uses the unbiased estimator 1 - C(n-c,k)/C(n,k).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
