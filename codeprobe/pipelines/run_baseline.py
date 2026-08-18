"""Baseline runner for the benchmark suite.

Examples:
    python pipelines/run_baseline.py --benchmark all --limit 10
    python pipelines/run_baseline.py --benchmark humaneval --limit 1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.runner import run_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the benchmark suite")
    parser.add_argument("--config", default="config/run_config.yaml", help="Path to the run config")
    parser.add_argument(
        "--strategy",
        default="zero_shot",
        choices=["zero_shot", "rag", "finetune", "base_local"],
        help=(
            "Strategy to run. zero_shot and rag call the configured API model. "
            "finetune runs the local 1.3b base plus the QLoRA adapter. "
            "base_local runs the same local 1.3b with no adapter, which is the "
            "control for the fine-tuned vs not comparison."
        ),
    )
    parser.add_argument(
        "--benchmark",
        default="all",
        choices=["all", "humaneval", "mbpp_subset", "humaneval_cpp"],
        help="Benchmark to run",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit tasks per benchmark")
    parser.add_argument("--output-dir", default="results", help="Directory for CSV output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detailed_path, summary_path = run_suite(
        config_path=Path(args.config),
        strategy=args.strategy,
        benchmark=args.benchmark,
        limit=args.limit,
        output_dir=Path(args.output_dir),
    )
    print(f"detailed results: {detailed_path}")
    print(f"summary results:   {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
