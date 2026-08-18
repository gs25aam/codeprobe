"""
Build the QLoRA training set from MBPP's train split.

Why this replaces the previous data:

  data/finetune/combined_train.jsonl   raw scraped source files, no instruction
                                       markers at all. This is what the first
                                       adapter was trained on.
  data/finetune/instruction_train.jsonl instruction formatted, but the answers
                                       are stdin scripts built on input() and
                                       print(). The benchmark imports a function
                                       and asserts on its return value, so that
                                       teaches the wrong output shape.

MBPP's own train split is the natural source: the prompt field is a one line
task description and the code field is a real function, which is exactly the
shape the benchmark scores.

Split hygiene: training uses train + prompt, validation uses the validation
split, and the test split is never touched. evaluation/benchmarks.py loads
mbpp from the test split, so there is no leakage between fine-tuning and
evaluation.

Usage:
    python pipelines/finetune/prepare_mbpp_instructions.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompt_format import EOT_TOKEN, build_instruction_prompt, build_training_text


DATASET = "google-research-datasets/mbpp"
CONFIG = "sanitized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MBPP instruction data")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "finetune"),
    )
    return parser.parse_args()


def build_rows(split_names: list[str]) -> list[dict[str, str]]:
    from datasets import load_dataset

    rows: list[dict[str, str]] = []

    for split in split_names:
        dataset = load_dataset(DATASET, CONFIG, split=split)

        for record in dataset:
            problem = (record.get("prompt") or "").strip()
            solution = (record.get("code") or "").strip()

            if not problem or not solution:
                continue

            # The bare description does not say what to call the function, but
            # the tests do. Showing one assert pins the required name and
            # signature, which is the single most common reason a correct
            # looking answer fails the benchmark.
            tests = record.get("test_list") or []
            if tests:
                problem = f"{problem}\nYour code should satisfy: {tests[0]}"

            rows.append(
                {
                    "text": build_training_text(problem, solution),
                    "prompt": build_instruction_prompt(problem),
                    # The terminator is written into the completion itself
                    # rather than left for the trainer to append. Relying on
                    # the trainer to add it produced an adapter that never
                    # emitted a stop token, so generation ran to the token
                    # limit and decayed into repeated characters.
                    "completion": f"{solution}\n{EOT_TOKEN}",
                    "task_id": str(record.get("task_id", "")),
                    "split": split,
                }
            )

    return rows


def write_jsonl(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows):4} rows -> {path}")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)

    print("Building MBPP instruction data")
    print(f"  format: DeepSeek-Coder instruct template (see prompt_format.py)")
    print()

    train_rows = build_rows(["train", "prompt"])
    val_rows = build_rows(["validation"])

    write_jsonl(train_rows, output_dir / "mbpp_instruct_train.jsonl")
    write_jsonl(val_rows, output_dir / "mbpp_instruct_val.jsonl")

    print()
    print("sample training example")
    print("-" * 60)
    print(train_rows[0]["text"][:700])
    print("-" * 60)

    defines_function = sum(
        1 for row in train_rows if row["completion"].lstrip().startswith("def ")
    )
    print()
    print(f"answers that define a function: {defines_function}/{len(train_rows)}")
    print("(the old instruction_train.jsonl managed 1/30)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
