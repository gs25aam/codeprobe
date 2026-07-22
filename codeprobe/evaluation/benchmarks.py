"""Benchmark loading and normalisation for the baseline runner.

The loader is intentionally defensive. The Hugging Face datasets used by the
project have slightly different field names across benchmark variants, so the
code normalises them into one internal task shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Iterable


@dataclass(frozen=True)
class BenchmarkTask:
    benchmark: str
    language: str
    task_id: str
    prompt: str
    tests: str
    canonical_solution: str = ""
    entry_point: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


DATASET_CANDIDATES: dict[str, list[tuple[str, str | None, str]]] = {
    "humaneval": [
        ("openai/openai_humaneval", None, "test"),
    ],
    "mbpp_subset": [
        ("google-research-datasets/mbpp", "sanitized", "test"),
        ("google-research-datasets/mbpp", "full", "test"),
    ],
    "humaneval_cpp": [
        ("nuprl/MultiPL-E", "humaneval-cpp", "test"),
    ],
}


def _first_present(row: dict[str, Any], *names: str, default: Any = "") -> Any:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return default


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value)


def _extract_python_signature(code: str) -> str:
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") and stripped.endswith(":"):
            return stripped
    return ""


def _extract_cpp_signature(code: str) -> str:
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "(" in stripped and (stripped.endswith(";") or stripped.endswith("{")):
            return stripped
    return ""


def _build_prompt(row: dict[str, Any], language: str) -> str:
    prompt = _as_text(_first_present(row, "prompt", "text", "question", default=""))
    code = _as_text(_first_present(row, "code", "canonical_solution", default=""))

    if language == "python":
        signature = _extract_python_signature(code)
    else:
        signature = _extract_cpp_signature(code)

    if signature and signature not in prompt:
        prompt = f"{prompt.rstrip()}\n\n{signature}\n"
    elif not prompt.endswith("\n"):
        prompt = f"{prompt}\n"

    return prompt


def _build_tests(row: dict[str, Any]) -> str:
    parts: list[str] = []
    imports = _first_present(row, "test_imports", default="")
    if imports:
        parts.append(_as_text(imports).strip())
    tests = _first_present(row, "test", "tests", "test_list", "challenge_test_list", default="")
    if tests:
        parts.append(_as_text(tests).strip())
    return "\n".join(part for part in parts if part).strip()


def _load_dataset(candidate: tuple[str, str | None, str]):
    from datasets import load_dataset

    repo_id, config_name, split_name = candidate
    if config_name is None:
        return load_dataset(repo_id, split=split_name)
    return load_dataset(repo_id, config_name, split=split_name)


def _normalise_rows(
    rows: Iterable[dict[str, Any]],
    benchmark: str,
    language: str,
) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    for index, row in enumerate(rows):
        task_id = _as_text(_first_present(row, "task_id", "id", default=f"{benchmark}/{index}"))
        prompt = _build_prompt(row, language)
        tests = _build_tests(row)
        canonical_solution = _as_text(_first_present(row, "canonical_solution", "code", default=""))
        entry_point = _as_text(_first_present(row, "entry_point", default=""))
        tasks.append(
            BenchmarkTask(
                benchmark=benchmark,
                language=language,
                task_id=task_id,
                prompt=prompt,
                tests=tests,
                canonical_solution=canonical_solution,
                entry_point=entry_point,
                metadata={k: v for k, v in row.items() if k not in {"prompt", "text", "test", "tests", "test_list", "challenge_test_list", "canonical_solution", "code"}},
            )
        )
    return tasks


def _select_subset(tasks: list[BenchmarkTask], limit: int | None, seed: int) -> list[BenchmarkTask]:
    if limit is None or limit >= len(tasks):
        return tasks
    rng = random.Random(seed)
    ordered = sorted(tasks, key=lambda task: task.task_id)
    chosen = rng.sample(ordered, k=limit)
    chosen.sort(key=lambda task: task.task_id)
    return chosen


def load_benchmark_tasks(benchmark: str, limit: int | None = None, seed: int = 42) -> list[BenchmarkTask]:
    if benchmark not in DATASET_CANDIDATES:
        raise ValueError(f"unknown benchmark: {benchmark}")

    last_error: Exception | None = None
    for candidate in DATASET_CANDIDATES[benchmark]:
        try:
            dataset = _load_dataset(candidate)
            rows = list(dataset)
            language = "cpp" if benchmark == "humaneval_cpp" else "python"
            tasks = _normalise_rows(rows, benchmark, language)
            return _select_subset(tasks, limit, seed)
        except Exception as exc:  # pragma: no cover - surfaced in the CLI
            last_error = exc

    raise RuntimeError(f"could not load benchmark {benchmark}") from last_error
