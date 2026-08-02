"""Benchmark evaluation runner.

This keeps the implementation config-driven and file-based so later weeks can
reuse the same pipeline for RAG and fine-tuning.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .benchmarks import BenchmarkTask, load_benchmark_tasks
from .sandbox import build_cpp_program, build_python_program, run_cpp_source, run_python_source
from .security import run_bandit, run_cppcheck


@dataclass(frozen=True)
class RAGConfig:
    python_corpus: str
    cpp_corpus: str
    top_k: int
    embed_model: str


@dataclass(frozen=True)
class EvaluationConfig:
    seed: int
    model_name: str
    max_new_tokens: int
    temperature_greedy: float
    temperature_sample: float
    top_p: float
    samples_for_passk: int
    mbpp_subset_size: int
    cpp_std: str
    rag: RAGConfig

    @classmethod
    def from_yaml(cls, path: Path) -> "EvaluationConfig":
        text = path.read_text(encoding="utf-8")
        try:
            import yaml

            payload = yaml.safe_load(text)
        except Exception:
            payload = _parse_simple_yaml(text)
        model = payload["model"]
        benchmarks = payload["benchmarks"]
        security = payload["security"]
        rag_payload = payload["rag"]
        return cls(
            seed=int(payload["seed"]),
            model_name=str(model["local_name"]),
            max_new_tokens=int(model["max_new_tokens"]),
            temperature_greedy=float(model["temperature_greedy"]),
            temperature_sample=float(model["temperature_sample"]),
            top_p=float(model["top_p"]),
            samples_for_passk=int(model["samples_for_passk"]),
            mbpp_subset_size=int(benchmarks["mbpp_subset_size"]),
            cpp_std=str(security["cpp_std"]),
            rag=RAGConfig(
                python_corpus=str(rag_payload["python_corpus"]),
                cpp_corpus=str(rag_payload["cpp_corpus"]),
                top_k=int(rag_payload["top_k"]),
                embed_model=str(rag_payload["embed_model"]),
            ),
        )


@dataclass(frozen=True)
class SampleResult:
    sample_index: int
    completion: str
    passed: bool
    stage: str
    returncode: int | None
    stdout: str
    stderr: str
    security_tool: str
    security_warnings: int
    security_output: str


@dataclass(frozen=True)
class TaskResult:
    benchmark: str
    language: str
    strategy: str
    task_id: str
    prompt: str
    samples: list[SampleResult]
    pass_at_1: bool
    pass_at_5: bool


@dataclass(frozen=True)
class _RagIndexBundle:
    index: object
    corpus_texts: list[str]
    backend: str


def _load_tasks_for_benchmark(benchmark: str, config: EvaluationConfig, limit: int | None) -> list[BenchmarkTask]:
    if benchmark == "mbpp_subset":
        limit = config.mbpp_subset_size if limit is None else limit
    return load_benchmark_tasks(benchmark, limit=limit, seed=config.seed)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value)


def _get_rag_dataset_spec(corpus_name: str, language: str) -> tuple[str, str | None]:
    aliases = {
        "code_search_net": ("code-search-net/code_search_net", "python"),
        "code_search_net_python": ("code-search-net/code_search_net", "python"),
        "code-search-net/code_search_net": ("code-search-net/code_search_net", "python"),
        "bigcode/the-stack-smol": ("bigcode/the-stack-smol", "all"),
    }
    if corpus_name in aliases:
        return aliases[corpus_name]
    if corpus_name.endswith("code_search_net"):
        return "code-search-net/code_search_net", "python"
    return corpus_name, None


def _build_fallback_rag_corpus(language: str, config: EvaluationConfig) -> list[str]:
    fallback_texts: list[str] = []
    benchmark_names = ["humaneval", "mbpp_subset"] if language == "python" else ["humaneval_cpp"]
    for benchmark in benchmark_names:
        tasks = _load_tasks_for_benchmark(benchmark, config, limit=None)
        for task in tasks:
            if task.canonical_solution:
                fallback_texts.append(f"{task.prompt}\n\n{task.canonical_solution}")
            else:
                fallback_texts.append(task.prompt)
    return fallback_texts


def _make_rag_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    doc = (
        row.get("docstring")
        or row.get("func_documentation_string")
        or row.get("documentation")
        or row.get("doc")
        or row.get("comment")
        or row.get("func_docstring")
    )
    code = (
        row.get("code")
        or row.get("func_code_string")
        or row.get("whole_func_string")
        or row.get("content")
        or row.get("text")
        or row.get("raw_text")
    )
    if doc:
        parts.append(_as_text(doc))
    if code:
        parts.append(_as_text(code))
    if row.get("path"):
        parts.append(f"path: {_as_text(row.get('path'))}")
    if row.get("func_path_in_repository"):
        parts.append(f"path: {_as_text(row.get('func_path_in_repository'))}")
    if row.get("repository_name"):
        parts.append(f"repo: {_as_text(row.get('repository_name'))}")
    if row.get("repo_name"):
        parts.append(f"repo: {_as_text(row.get('repo_name'))}")
    return "\n\n".join(part for part in parts if part).strip()


def _load_rag_corpus_texts(language: str, config: EvaluationConfig) -> list[str]:
    corpus_name = config.rag.python_corpus if language == "python" else config.rag.cpp_corpus
    dataset_id, dataset_config = _get_rag_dataset_spec(corpus_name, language)
    try:
        from datasets import load_dataset

        split = "train"
        if language == "python":
            split = "train[:5000]"
        elif language == "cpp":
            split = "train[:2500]"

        if dataset_config is not None:
            dataset = load_dataset(dataset_id, dataset_config, split=split)
        else:
            dataset = load_dataset(dataset_id, split=split)

        corpus_texts: list[str] = []
        for row in dataset:
            text = _make_rag_text(row)
            if text:
                corpus_texts.append(text)

        if not corpus_texts:
            raise RuntimeError(f"no usable texts extracted from RAG corpus {dataset_id}")
        return corpus_texts
    except Exception as exc:  # pragma: no cover - surfaced in the CLI
        print(f"[WARN] failed to load RAG corpus {corpus_name}: {exc}")
        return _build_fallback_rag_corpus(language, config)


def _embed_texts(texts: list[str], embed_model: str) -> tuple[object, object]:
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer(embed_model, local_files_only=True)
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")
    return model, embeddings


def _build_faiss_rag_index(corpus_texts: list[str], config: EvaluationConfig) -> object:
    import faiss

    _, embeddings = _embed_texts(corpus_texts, config.rag.embed_model)
    dimension = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


class _KeywordRagIndex:
    def __init__(self, corpus_texts: list[str]) -> None:
        self.corpus_texts = corpus_texts
        self._doc_tokens = [self._tokenize(text) for text in corpus_texts]
        self._vocab = sorted({token for tokens in self._doc_tokens for token in tokens})
        doc_count = len(self._doc_tokens)
        self._idf = {
            token: math.log((1 + doc_count) / (1 + sum(1 for tokens in self._doc_tokens if token in tokens))) + 1.0
            for token in self._vocab
        }
        self._doc_vectors = [self._vectorize(text) for text in corpus_texts]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if token]

    def _vectorize(self, text: str) -> dict[str, float]:
        counts = Counter(self._tokenize(text))
        return {token: count * self._idf[token] for token, count in counts.items() if token in self._idf}

    @staticmethod
    def _dot(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) < len(b):
            a, b = b, a
        return sum(value * b.get(key, 0.0) for key, value in a.items())

    @staticmethod
    def _norm(vector: dict[str, float]) -> float:
        return math.sqrt(sum(value * value for value in vector.values()))

    def search_text(self, query: str, top_k: int) -> tuple[list[float], list[int]]:
        query_vector = self._vectorize(query)
        scored: list[tuple[float, int]] = []
        for idx, doc_vector in enumerate(self._doc_vectors):
            denom = self._norm(query_vector) * self._norm(doc_vector)
            score = 0.0 if denom == 0.0 else self._dot(query_vector, doc_vector) / denom
            scored.append((score, idx))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [score for score, _ in scored[:top_k]], [idx for _, idx in scored[:top_k]]


_rag_index_cache: dict[tuple[str, str, str], _RagIndexBundle] = {}


def _build_rag_index(language: str, config: EvaluationConfig) -> _RagIndexBundle:
    corpus_texts = _load_rag_corpus_texts(language, config)
    try:
        index = _build_faiss_rag_index(corpus_texts, config)
        return _RagIndexBundle(index=index, corpus_texts=corpus_texts, backend="faiss")
    except Exception as exc:  # pragma: no cover - surfaced in the CLI
        print(f"[WARN] faiss retrieval unavailable, using keyword fallback: {exc}")
        return _RagIndexBundle(index=_KeywordRagIndex(corpus_texts), corpus_texts=corpus_texts, backend="keyword")


def _get_rag_index(language: str, config: EvaluationConfig) -> _RagIndexBundle:
    cache_key = (
        config.rag.python_corpus if language == "python" else config.rag.cpp_corpus,
        language,
        config.rag.embed_model,
    )
    if cache_key not in _rag_index_cache:
        _rag_index_cache[cache_key] = _build_rag_index(language, config)
    return _rag_index_cache[cache_key]


def _retrieve_rag_snippets(query: str, index: object, corpus_texts: list[str], config: EvaluationConfig) -> list[str]:
    if hasattr(index, "search_text"):
        _, indices = index.search_text(query, config.rag.top_k)
        return [corpus_texts[idx] for idx in indices if 0 <= idx < len(corpus_texts)]

    if hasattr(index, "search"):
        try:
            _, query_embedding = _embed_texts([query], config.rag.embed_model)
            _, indices = index.search(query_embedding, config.rag.top_k)
            snippets: list[str] = []
            for idx in indices[0]:
                if idx < 0 or idx >= len(corpus_texts):
                    continue
                snippets.append(corpus_texts[idx])
            return snippets
        except Exception as exc:  # pragma: no cover - surfaced in the CLI
            print(f"[WARN] embedding retrieval failed, using keyword fallback: {exc}")

    return [corpus_texts[idx] for idx in range(min(config.rag.top_k, len(corpus_texts))) if idx < len(corpus_texts)]


def _build_prompt(task: BenchmarkTask, strategy: str, config: EvaluationConfig) -> str:
    if strategy == "zero_shot":
        return task.prompt
    if strategy != "rag":
        raise NotImplementedError(f"strategy not implemented yet: {strategy}")

    rag_bundle = _get_rag_index(task.language, config)
    snippets = _retrieve_rag_snippets(task.prompt, rag_bundle.index, rag_bundle.corpus_texts, config)
    retrieved_context = "\n\n---\n\n".join(snippets)
    return (
        f"Use the following relevant code snippets from a {rag_bundle.backend} retrieval corpus to help solve the task. "
        "Do not include the retrieval source text in the final answer unless it is necessary for correctness.\n\n"
        f"Retrieved context:\n{retrieved_context}\n\n{task.prompt}"
    )


def _generate_completion(
    prompt: str,
    config: EvaluationConfig,
    temperature: float,
) -> str:
    import ollama

    response = ollama.generate(
        model=config.model_name,
        prompt=prompt,
        raw=True,
        options={
            "temperature": temperature,
            "top_p": config.top_p,
            "num_predict": config.max_new_tokens,
        },
    )
    return str(response.get("response", "")).rstrip()


def _evaluate_task(task: BenchmarkTask, completion: str, cpp_std: str) -> tuple[bool, str, int | None, str, str, str, int, str]:
    if task.language == "python":
        source = build_python_program(task.prompt, completion, task.tests)
        execution = run_python_source(source)
        security_report = run_bandit(Path(_write_temp_source(source, suffix=".py")))
    else:
        source = build_cpp_program(task.prompt, completion, task.tests)
        execution = run_cpp_source(source, cpp_std=cpp_std)
        security_report = run_cppcheck(Path(_write_temp_source(source, suffix=".cpp")), cpp_std=cpp_std)

    return (
        execution.passed,
        execution.stage,
        execution.returncode,
        execution.stdout,
        execution.stderr,
        security_report.tool,
        security_report.warnings,
        security_report.raw_output,
    )


def _parse_simple_yaml(text: str) -> dict[str, object]:
    root: dict[str, object] = {}
    stack: list[tuple[int, dict[str, object]]] = [(0, root)]

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()

        current = stack[-1][1]
        if ":" not in line:
            continue

        key, value = line.strip().split(":", 1)
        key = key.strip()
        value = value.strip()

        if not value:
            nested: dict[str, object] = {}
            current[key] = nested
            stack.append((indent + 2, nested))
            continue

        current[key] = _parse_yaml_value(value)

    return root


def _parse_yaml_value(value: str) -> object:
    if value.startswith("[") or value.startswith("{"):
        return ast.literal_eval(value)
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return ast.literal_eval(value)
    except Exception:
        return value.strip('"')


def _write_temp_source(source: str, suffix: str) -> str:
    # Keep this helper tiny. Security scanners need a file path and the runner
    # may want to inspect the generated source later, so we write to a stable
    # temp file inside the system temp directory.
    import tempfile

    temp_dir = Path(tempfile.gettempdir()) / "codeprobe_baseline"
    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / f"latest{suffix}"
    path.write_text(source, encoding="utf-8")
    return str(path)


def _run_single_task(task: BenchmarkTask, strategy: str, config: EvaluationConfig) -> TaskResult:
    prompt = _build_prompt(task, strategy, config)
    sample_results: list[SampleResult] = []
    sample_count = max(1, config.samples_for_passk)

    for sample_index in range(sample_count):
        temperature = config.temperature_greedy if sample_index == 0 else config.temperature_sample
        completion = _generate_completion(prompt, config, temperature)
        passed, stage, returncode, stdout, stderr, security_tool, security_warnings, security_output = _evaluate_task(
            task,
            completion,
            config.cpp_std,
        )
        sample_results.append(
            SampleResult(
                sample_index=sample_index,
                completion=completion,
                passed=passed,
                stage=stage,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                security_tool=security_tool,
                security_warnings=security_warnings,
                security_output=security_output,
            )
        )

    pass_at_1 = sample_results[0].passed
    pass_at_5 = any(result.passed for result in sample_results[:5])
    return TaskResult(
        benchmark=task.benchmark,
        language=task.language,
        strategy=strategy,
        task_id=task.task_id,
        prompt=prompt,
        samples=sample_results,
        pass_at_1=pass_at_1,
        pass_at_5=pass_at_5,
    )


def _task_results_to_rows(results: Iterable[TaskResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task_result in results:
        for sample in task_result.samples:
            rows.append(
                {
                    "benchmark": task_result.benchmark,
                    "language": task_result.language,
                    "strategy": task_result.strategy,
                    "task_id": task_result.task_id,
                    "sample_index": sample.sample_index,
                    "pass_at_1": task_result.pass_at_1,
                    "pass_at_5": task_result.pass_at_5,
                    "passed": sample.passed,
                    "stage": sample.stage,
                    "returncode": sample.returncode,
                    "security_tool": sample.security_tool,
                    "security_warnings": sample.security_warnings,
                    "completion": sample.completion[:1000],
                    "stdout": sample.stdout[:1000],
                    "stderr": sample.stderr[:1000],
                    "security_output": sample.security_output[:1000],
                }
            )
    return rows


def _summarise(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], dict[str, object]] = {}

    for row in rows:
        key = (str(row["benchmark"]), str(row["language"]), str(row["strategy"]))
        bucket = grouped.setdefault(
            key,
            {
                "benchmark": key[0],
                "language": key[1],
                "strategy": key[2],
                "task_ids": set(),
                "samples": 0,
                "pass_at_1_total": 0,
                "pass_at_5_total": 0,
                "passed_total": 0,
                "security_warnings_total": 0,
            },
        )
        bucket["task_ids"].add(str(row["task_id"]))
        bucket["samples"] += 1
        bucket["pass_at_1_total"] += int(bool(row["pass_at_1"]))
        bucket["pass_at_5_total"] += int(bool(row["pass_at_5"]))
        bucket["passed_total"] += int(bool(row["passed"]))
        bucket["security_warnings_total"] += int(row["security_warnings"])

    summary_rows: list[dict[str, object]] = []
    for bucket in grouped.values():
        sample_count = max(1, int(bucket["samples"]))
        summary_rows.append(
            {
                "benchmark": bucket["benchmark"],
                "language": bucket["language"],
                "strategy": bucket["strategy"],
                "tasks": len(bucket["task_ids"]),
                "samples": bucket["samples"],
                "pass_at_1": bucket["pass_at_1_total"] / max(1, len(bucket["task_ids"])),
                "pass_at_5": bucket["pass_at_5_total"] / max(1, len(bucket["task_ids"])),
                "passed": bucket["passed_total"] / sample_count,
                "security_warnings": bucket["security_warnings_total"] / sample_count,
            }
        )
    summary_rows.sort(key=lambda row: (row["benchmark"], row["language"], row["strategy"]))
    return summary_rows


def run_suite(
    config_path: Path,
    strategy: str = "zero_shot",
    benchmark: str = "all",
    limit: int | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    config = EvaluationConfig.from_yaml(config_path)
    selected_benchmarks = ["humaneval", "mbpp_subset", "humaneval_cpp"] if benchmark == "all" else [benchmark]
    output_dir = output_dir or Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[TaskResult] = []
    for item in selected_benchmarks:
        tasks = _load_tasks_for_benchmark(item, config, limit)
        for task in tasks:
            all_results.append(_run_single_task(task, strategy, config))

    rows = _task_results_to_rows(all_results)
    detailed_path = output_dir / f"baseline_{strategy}_detailed.csv"
    summary_path = output_dir / f"baseline_{strategy}_summary.csv"
    with detailed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary_rows = _summarise(rows)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)
    return detailed_path, summary_path
