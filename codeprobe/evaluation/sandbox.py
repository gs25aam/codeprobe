"""Minimal sandbox execution for generated Python and C++ code."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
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
            # Decode as UTF-8 rather than the Windows locale codepage. Generated
            # code regularly contains non-ASCII bytes, and with the cp1252
            # default the subprocess reader thread dies on them, which leaves
            # stdout/stderr as None and takes the whole run down.
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        passed = completed.returncode == 0
        stage = "run" if passed else "run_failed"
        return ExecutionResult(
            passed=passed,
            stage=stage,
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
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
                # Link the runtime in so the produced binary does not need
                # libstdc++-6.dll and friends on PATH. Without this a MinGW
                # build compiles fine and then fails to start, which shows up
                # as a misleading run_failed rather than an environment problem.
                "-static",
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
                    encoding="utf-8",
                    errors="replace",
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


def _defines_top_level(code: str) -> bool:
    """True when the code declares something at column 0, so it stands alone."""
    return re.search(r"^(def|class|import|from)\s", code, re.MULTILINE) is not None


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def keep_definitions_only(code: str) -> str:
    """
    Keep imports and definitions, drop loose top-level statements.

    Without a working stop token the model answers the question and then keeps
    writing, and whatever follows is drawn from its pretraining data. Asked to
    print 1 to 2000 it produced the correct function and then an unrelated
    Portuguese ticket-price script:

        def print_numbers(n): ...          <- the answer
        print_numbers(2000)
        ingressos = int(input("Quantos ingressos..."))   <- pretraining bleed

    All of that parses, so neither the stop markers nor a parse check removes
    it. It is not harmless either: a stray input() raises EOFError as soon as
    the sandbox runs the file, so the task fails before the assertions run.

    The benchmark asks for a function and calls it from its own test block, so
    imports, functions and classes are kept and everything else is dropped.
    Code that cannot be parsed is returned unchanged for the caller to handle.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code

    keep = (
        ast.Import,
        ast.ImportFrom,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
    )

    wanted = [node for node in tree.body if isinstance(node, keep)]

    # Nothing to keep means the model answered with a bare script. Returning it
    # unchanged is better than returning an empty string.
    if not wanted:
        return code

    lines = code.splitlines()
    chunks: list[str] = []

    # Without a working stop token the model often answers, then answers again,
    # producing the same function several times over until it runs out of
    # tokens. Every copy is valid Python, so nothing upstream removes them and
    # the reader sees one answer repeated eight times. Keeping the first
    # definition of each name collapses that back to the real answer, and a
    # redefinition would have shadowed the earlier one anyway.
    seen: set[tuple[str, str]] = set()

    for node in wanted:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = (type(node).__name__, node.name)
            if key in seen:
                continue
            seen.add(key)

        start = node.lineno - 1
        end = getattr(node, "end_lineno", node.lineno)

        # Include any decorators, which sit above the node's own line number.
        for decorator in getattr(node, "decorator_list", []):
            start = min(start, decorator.lineno - 1)

        chunk = "\n".join(lines[start:end])

        # Imports repeat for the same reason; drop exact duplicates too.
        if chunk in chunks:
            continue

        chunks.append(chunk)

    return "\n".join(chunks).rstrip()


def longest_parseable_python(code: str) -> str:
    """
    Return the longest leading run of lines that still parses as Python.

    A model without a working stop token writes the answer and then keeps
    going, and what follows is usually prose, a stray call, or a second draft:

        def check_distinct(test_tup):
          res = all(...)
          return res
         anys Simplified and efficient code      <- starts here

    That trailing text makes the file unparseable, so the sample fails for
    formatting reasons while the function above it is correct. Trimming from
    the end until the source parses recovers the real answer.

    Only whole lines are dropped, so a correct function is never cut mid-body,
    and code that already parses is returned untouched.
    """
    if _is_valid_python(code):
        return code

    lines = code.splitlines()
    for end in range(len(lines) - 1, 0, -1):
        candidate = "\n".join(lines[:end]).rstrip()
        if candidate and _is_valid_python(candidate):
            return candidate

    return code


def build_python_program(prompt: str, completion: str, tests: str) -> str:
    """
    Assemble a runnable Python program.

    Instruction-style output already contains the whole function, so it is used
    as-is. Completion-style output is only the indented body and needs the
    prompt in front of it or there is no function to call.

    The prompt is only prepended when it is itself valid Python. HumanEval
    prompts are (a def plus its docstring), but MBPP prompts are an English
    description with a signature appended, and pasting that into a source file
    would be a syntax error.
    """
    completion = longest_parseable_python(completion.rstrip())
    completion = keep_definitions_only(completion)
    tests = tests.strip()

    if _defines_top_level(completion) or not _is_valid_python(prompt):
        parts = [completion]
    else:
        parts = [prompt.rstrip(), completion]

    if tests:
        parts.append(tests)

    return "\n".join(part for part in parts if part) + "\n"


def build_cpp_program(prompt: str, completion: str, tests: str) -> str:
    """
    Assemble a compilable C++ translation unit.

    MultiPL-E prompts carry the #include lines and the function signature with
    its opening brace, and the test block opens with the matching closing brace.
    Dropping the prompt therefore leaves a stray '}' and the program can never
    compile, whatever the model wrote.

    If the model emitted its own #include lines it produced a whole translation
    unit, so the prompt is skipped and the test block's leading brace is removed
    to keep the braces balanced.
    """
    completion = completion.rstrip()
    tests = tests.strip()

    if "#include" in completion:
        if tests.startswith("}"):
            tests = tests[1:].lstrip("\n")
        parts = [completion]
    else:
        parts = [prompt.rstrip(), completion]

    if tests:
        parts.append(tests)

    return "\n".join(part for part in parts if part) + "\n"
