"""Minimal sandbox execution for generated Python and C++ code."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


@dataclass
class ExecutionResult:
    passed: bool
    stage: str
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


def _run_command(command: list[str], cwd: Path, timeout_seconds: int) -> ExecutionResult:
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        passed = completed.returncode == 0
        stage = "run" if passed else "run_failed"
        return ExecutionResult(
            passed=passed,
            stage=stage,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        return ExecutionResult(
            passed=False,
            stage="timeout",
            returncode=None,
            stdout=exc.stdout or "",
            stderr=exc.stderr or f"timed out after {timeout_seconds}s",
            timed_out=True,
        )


def run_python_source(source: str, timeout_seconds: int = 20) -> ExecutionResult:
    with tempfile.TemporaryDirectory() as temp_dir:
        workdir = Path(temp_dir)
        source_path = workdir / "solution.py"
        source_path.write_text(source, encoding="utf-8")
        return _run_command([sys.executable, str(source_path)], workdir, timeout_seconds)


def run_cpp_source(
    source: str,
    timeout_seconds: int = 20,
    compiler: str = "g++",
    cpp_std: str = "c++17",
) -> ExecutionResult:
    with tempfile.TemporaryDirectory() as temp_dir:
        workdir = Path(temp_dir)
        source_path = workdir / "solution.cpp"
        source_path.write_text(source, encoding="utf-8")

        candidates = [cpp_std]
        if cpp_std in {"c++17", "gnu++17"}:
            candidates.extend(["gnu++14", "c++14"])

        last_result: ExecutionResult | None = None
        for candidate_std in candidates:
            exe_path = workdir / f"solution_{candidate_std.replace('+', 'p')}.exe"
            compile_command = [
                compiler,
                f"-std={candidate_std}",
                "-O0",
                "-w",
                str(source_path),
            ]
            if "17" in candidate_std:
                compile_command.append("-lstdc++fs")
            compile_command.extend(["-o", str(exe_path)])

            try:
                completed = subprocess.run(
                    compile_command,
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                last_result = ExecutionResult(
                    passed=False,
                    stage="compile_timeout",
                    returncode=None,
                    stdout=exc.stdout or "",
                    stderr=exc.stderr or f"timed out after {timeout_seconds}s",
                    timed_out=True,
                )
                continue

            if completed.returncode != 0:
                last_result = ExecutionResult(
                    passed=False,
                    stage="compile_failed",
                    returncode=completed.returncode,
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                )
                continue

            return _run_command([str(exe_path)], workdir, timeout_seconds)

        return last_result or ExecutionResult(
            passed=False,
            stage="compile_failed",
            returncode=None,
            stdout="",
            stderr="compile failed without diagnostics",
        )


def build_python_program(prompt: str, completion: str, tests: str) -> str:
    parts = [prompt.rstrip(), completion.rstrip()]
    if tests.strip():
        parts.append(tests.strip())
    return "\n".join(parts) + "\n"


def build_cpp_program(prompt: str, completion: str, tests: str) -> str:
    parts = [prompt.rstrip(), completion.rstrip()]
    if tests.strip():
        parts.append(tests.strip())
    return "\n".join(parts) + "\n"
