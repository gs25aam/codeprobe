"""
Statistical comparison of two CodeProbe evaluation arms.

Three problems with the previous version are corrected here, all of which
affected what the results were allowed to claim.

1. Pseudoreplication. It counted every generated sample as an independent
   observation, so a 5 task run with 10 samples each was analysed as n=50.
   The 10 samples for one task are repeated draws on the same problem, not
   independent evidence, and inflating n that way makes p-values far too easy
   to obtain. Everything here aggregates to one score per task first.

2. Unpaired tests on paired data. Both arms answer the same tasks, so the
   comparison is paired. Treating the arms as independent groups throws away
   that structure and loses power. This uses paired tests.

3. Kruskal-Wallis on binary outcomes. Kruskal-Wallis ranks continuous or
   ordinal data. For pass/fail per task the paired counterpart is McNemar's
   test, with a paired Wilcoxon on per-task pass@1 rates when the scores are
   fractional rather than binary.

Usage:
    python analysis/statistical_analysis.py
    python analysis/statistical_analysis.py --dir results_v2 --a base_local --b finetune
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path


# Below this many tasks, no significance test is reported. With a handful of
# tasks any p-value is noise, and quoting one implies more evidence than exists.
MIN_TASKS_FOR_TESTING = 6


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k, Chen et al. 2021."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def load_per_task(path: Path) -> dict[str, dict[str, int]]:
    """Collapse a detailed CSV to one record per task."""
    per_task: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "c": 0, "security": 0}
    )

    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            task = row["task_id"]
            per_task[task]["n"] += 1
            if row["passed"].strip().lower() in {"true", "1"}:
                per_task[task]["c"] += 1
            try:
                per_task[task]["security"] += int(row["security_warnings"] or 0)
            except ValueError:
                pass

    return dict(per_task)


def describe(name: str, per_task: dict[str, dict[str, int]]) -> None:
    tasks = sorted(per_task)
    samples = sum(per_task[t]["n"] for t in tasks)
    correct = sum(per_task[t]["c"] for t in tasks)
    p1 = [pass_at_k(per_task[t]["n"], per_task[t]["c"], 1) for t in tasks]
    p5 = [pass_at_k(per_task[t]["n"], per_task[t]["c"], 5) for t in tasks]
    security = sum(per_task[t]["security"] for t in tasks)

    print(f"{name}")
    print(f"  tasks                : {len(tasks)}")
    print(f"  samples              : {samples}")
    print(f"  correct samples      : {correct}")
    print(f"  pass@1               : {sum(p1) / len(p1):.3f}" if p1 else "  pass@1: n/a")
    print(f"  pass@5               : {sum(p5) / len(p5):.3f}" if p5 else "  pass@5: n/a")
    print(f"  security per sample  : {security / samples:.2f}" if samples else "")
    print()


def compare(
    name_a: str,
    a: dict[str, dict[str, int]],
    name_b: str,
    b: dict[str, dict[str, int]],
) -> None:
    shared = sorted(set(a) & set(b))

    print("=" * 64)
    print(f"Paired comparison: {name_b} vs {name_a}")
    print("=" * 64)

    if not shared:
        print("No tasks in common, nothing to compare.")
        return

    scores_a = [pass_at_k(a[t]["n"], a[t]["c"], 1) for t in shared]
    scores_b = [pass_at_k(b[t]["n"], b[t]["c"], 1) for t in shared]
    diffs = [y - x for x, y in zip(scores_a, scores_b)]

    improved = sum(1 for d in diffs if d > 0)
    worsened = sum(1 for d in diffs if d < 0)
    unchanged = sum(1 for d in diffs if d == 0)

    print(f"  paired tasks         : {len(shared)}")
    print(f"  {name_b} better       : {improved}")
    print(f"  {name_a} better       : {worsened}")
    print(f"  tied                 : {unchanged}")
    print(f"  mean change in pass@1: {sum(diffs) / len(diffs):+.3f}")
    print()

    if len(shared) < MIN_TASKS_FOR_TESTING:
        print(f"  Only {len(shared)} paired tasks, below the {MIN_TASKS_FOR_TESTING}")
        print("  needed for a meaningful test. Report the direction of the effect")
        print("  and state that the sample is too small to establish significance.")
        print("  Run more benchmark tasks to test this properly.")
        return

    if improved + worsened == 0:
        print("  The two arms scored identically on every task, nothing to test.")
        return

    try:
        from scipy.stats import wilcoxon

        statistic, p_value = wilcoxon(scores_b, scores_a)
        print(f"  Wilcoxon signed-rank : statistic={statistic:.4f} p={p_value:.4f}")
        if p_value < 0.05:
            direction = name_b if sum(diffs) > 0 else name_a
            print(f"  Significant at p<0.05, favouring {direction}.")
        else:
            print("  Not significant at p<0.05.")
    except Exception as exc:
        print(f"  Wilcoxon unavailable: {exc}")

    # McNemar on solved-at-least-once, the paired test for binary outcomes.
    try:
        from scipy.stats import binomtest

        only_b = sum(1 for t in shared if b[t]["c"] > 0 and a[t]["c"] == 0)
        only_a = sum(1 for t in shared if a[t]["c"] > 0 and b[t]["c"] == 0)

        print()
        print(f"  solved only by {name_b}: {only_b}")
        print(f"  solved only by {name_a}: {only_a}")

        if only_a + only_b > 0:
            result = binomtest(only_b, only_a + only_b, 0.5)
            print(f"  McNemar exact p      : {result.pvalue:.4f}")
        else:
            print("  Both arms solve the same set of tasks, McNemar not applicable.")
    except Exception as exc:
        print(f"  McNemar unavailable: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two evaluation arms")
    parser.add_argument("--dir", default="results_v2")
    parser.add_argument("--a", default="base_local", help="baseline arm")
    parser.add_argument("--b", default="finetune", help="treatment arm")
    args = parser.parse_args()

    results_dir = Path(args.dir)

    print("=" * 64)
    print("CODEPROBE STATISTICAL ANALYSIS")
    print("=" * 64)
    print(f"results directory: {results_dir}")
    print()

    arms: dict[str, dict[str, dict[str, int]]] = {}

    for strategy in [args.a, args.b]:
        path = results_dir / f"baseline_{strategy}_detailed.csv"
        if not path.exists():
            print(f"missing: {path}")
            continue
        arms[strategy] = load_per_task(path)

    if not arms:
        print("No result files found. Run pipelines/run_baseline.py first.")
        return 1

    for name, per_task in arms.items():
        describe(name, per_task)

    if args.a in arms and args.b in arms:
        compare(args.a, arms[args.a], args.b, arms[args.b])

    print()
    print("Notes")
    print("  pass@k uses the unbiased estimator 1 - C(n-c,k)/C(n,k).")
    print("  Analysis is per task, not per sample, because repeated samples of")
    print("  one task are not independent observations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
