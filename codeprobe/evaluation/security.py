"""Wrappers for the security scanners used in the baseline runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
from pathlib import Path


@dataclass
class SecurityReport:
    tool: str
    warnings: int
    raw_output: str


def run_bandit(source_path: Path) -> SecurityReport:
    command = [
        "bandit",
        "-q",
        "-f",
        "json",
        str(source_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    output = completed.stdout.strip() or completed.stderr.strip()
    warnings = 0
    if completed.stdout.strip():
        try:
            payload = json.loads(completed.stdout)
            warnings = len(payload.get("results", []))
        except json.JSONDecodeError:
            warnings = 0
    return SecurityReport(tool="bandit", warnings=warnings, raw_output=output)


def run_cppcheck(source_path: Path, cpp_std: str = "c++17") -> SecurityReport:
    command = [
        "cppcheck",
        "--enable=warning,style,performance,portability",
        f"--std={cpp_std}",
        "--quiet",
        str(source_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    output = completed.stdout.strip() or completed.stderr.strip()
    warnings = 0
    for line in output.splitlines():
        if ":" in line:
            warnings += 1
    return SecurityReport(tool="cppcheck", warnings=warnings, raw_output=output)
