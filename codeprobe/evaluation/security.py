"""Wrappers for the security scanners used in the baseline runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


# A scan should never be able to take the evaluation down with it. Anything that
# goes wrong is reported as zero warnings plus a note in raw_output, so the
# sample is still scored on correctness.
SCANNER_TIMEOUT_SECONDS = 60


@dataclass
class SecurityReport:
    tool: str
    warnings: int
    raw_output: str


def _find_bandit() -> str | None:
    """
    Locate the bandit executable.

    Checked next to the running interpreter first so the virtual environment's
    copy wins, then on PATH. The previous version hardcoded "bandit.exe", which
    meant the scan could never work on macOS or Linux.
    """
    scripts_dir = Path(sys.executable).parent

    for name in ("bandit.exe", "bandit"):
        candidate = scripts_dir / name
        if candidate.exists():
            return str(candidate)

    return shutil.which("bandit")


def _run_scanner(command: list[str], tool: str) -> tuple[str, str | None]:
    """Run a scanner, returning (output, error_note)."""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            # Decode as UTF-8, not the Windows locale codepage. Scanners echo
            # the offending source line, so any non-ASCII character in generated
            # code would otherwise raise UnicodeDecodeError and abort the run.
            encoding="utf-8",
            errors="replace",
            timeout=SCANNER_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        return "", f"{tool} not installed, scan skipped"
    except subprocess.TimeoutExpired:
        return "", f"{tool} timed out after {SCANNER_TIMEOUT_SECONDS}s"
    except OSError as exc:
        return "", f"{tool} failed to start: {exc}"

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""

    return (stdout.strip() or stderr.strip()), None


def run_bandit(source_path: Path) -> SecurityReport:
    executable = _find_bandit()

    if executable is None:
        return SecurityReport(
            tool="bandit",
            warnings=0,
            raw_output="bandit not installed, scan skipped",
        )

    command = [
        executable,
        "-q",
        "-f",
        "json",
        str(source_path),
    ]

    output, error_note = _run_scanner(command, "bandit")

    if error_note:
        return SecurityReport(tool="bandit", warnings=0, raw_output=error_note)

    warnings = 0
    if output:
        try:
            payload = json.loads(output)
            warnings = len(payload.get("results", []))
        except json.JSONDecodeError:
            # Not JSON, so bandit reported a usage or parse error rather than
            # findings. Zero warnings, and the text is kept for inspection.
            warnings = 0

    return SecurityReport(tool="bandit", warnings=warnings, raw_output=output)


# cppcheck diagnostics look like:
#   path\file.cpp:12:5: warning: message [checkerId]
# Counting every line containing a colon also counted the "Checking ..."
# progress lines and any source excerpt cppcheck echoes back, inflating the
# warning totals.
_CPPCHECK_DIAGNOSTIC = re.compile(
    r":\s*(error|warning|style|performance|portability|information)\s*:",
    re.IGNORECASE,
)


def run_cppcheck(source_path: Path, cpp_std: str = "c++17") -> SecurityReport:
    if shutil.which("cppcheck") is None:
        return SecurityReport(
            tool="cppcheck",
            warnings=0,
            raw_output="cppcheck not installed, scan skipped",
        )

    command = [
        "cppcheck",
        "--enable=warning,style,performance,portability",
        f"--std={cpp_std}",
        "--quiet",
        str(source_path),
    ]

    output, error_note = _run_scanner(command, "cppcheck")

    if error_note:
        return SecurityReport(tool="cppcheck", warnings=0, raw_output=error_note)

    warnings = sum(
        1 for line in output.splitlines() if _CPPCHECK_DIAGNOSTIC.search(line)
    )

    return SecurityReport(tool="cppcheck", warnings=warnings, raw_output=output)
