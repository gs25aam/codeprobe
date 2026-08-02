from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.benchmarks import load_benchmark_tasks
from evaluation.runner import _make_rag_text


def test_load_benchmark_tasks_normalises_python_rows(monkeypatch) -> None:
    rows = [
        {
            "task_id": "HumanEval/0",
            "prompt": "def add(a, b):",
            "code": "def add(a, b):\n    return a + b",
            "test": "assert add(1, 2) == 3",
            "entry_point": "add",
        }
    ]

    monkeypatch.setattr("evaluation.benchmarks._load_dataset", lambda candidate: rows)

    tasks = load_benchmark_tasks("humaneval")
    assert len(tasks) == 1
    task = tasks[0]
    assert task.task_id == "HumanEval/0"
    assert task.language == "python"
    assert "assert add(1, 2) == 3" in task.tests
    assert task.prompt.endswith("\n")


def test_make_rag_text_prefers_documentation_then_code() -> None:
    text = _make_rag_text(
        {
            "docstring": "Return the sum.",
            "code": "def add(a, b):\n    return a + b",
            "repo_name": "demo",
        }
    )
    assert "Return the sum." in text
    assert "def add(a, b)" in text
    assert "repo: demo" in text


def test_load_benchmark_tasks_subset_is_stable(monkeypatch) -> None:
    rows = [
        {
            "task_id": f"task-{index}",
            "prompt": "def f(x):",
            "code": "def f(x):\n    return x",
            "test": "assert f(1) == 1",
        }
        for index in range(10)
    ]
    monkeypatch.setattr("evaluation.benchmarks._load_dataset", lambda candidate: rows)

    first = load_benchmark_tasks("humaneval", limit=3, seed=7)
    second = load_benchmark_tasks("humaneval", limit=3, seed=7)

    assert [task.task_id for task in first] == [task.task_id for task in second]
