"""
Setup check. Run on the work machine after install:

    python verify_setup.py

Checks python, the pip deps, ollama + the model, and cppcheck, then prints a
pass/fail list. Ends with "M1 complete" when local inference works. Read only.
"""

import importlib
import shutil
import subprocess
import sys

results = []


def record(name, passed, detail=""):
    results.append((name, passed, detail))
    tag = "PASS" if passed else "FAIL"
    line = f"[{tag}] {name}"
    if detail:
        line += f"  ->  {detail}"
    print(line)


def check_python():
    v = sys.version_info
    record("python 3.10+", v >= (3, 10), f"found {v.major}.{v.minor}.{v.micro}")


def check_imports():
    deps = {
        "huggingface-hub": "huggingface_hub",
        "datasets": "datasets",
        "ollama": "ollama",
        "faiss-cpu": "faiss",
        "sentence-transformers": "sentence_transformers",
        "bandit": "bandit",
        "scipy": "scipy",
        "pingouin": "pingouin",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "pyyaml": "yaml",
        "tqdm": "tqdm",
    }
    for pip_name, mod in deps.items():
        try:
            importlib.import_module(mod)
            record(f"import {pip_name}", True)
        except Exception as e:
            record(f"import {pip_name}", False, str(e).splitlines()[0])


def check_cppcheck():
    if not shutil.which("cppcheck"):
        record("cppcheck on PATH", False, "install from cppcheck.sourceforge.io")
        return
    try:
        out = subprocess.run(["cppcheck", "--version"], capture_output=True, text=True, timeout=20)
        record("cppcheck on PATH", True, out.stdout.strip() or out.stderr.strip())
    except Exception as e:
        record("cppcheck on PATH", False, str(e))


def check_compiler():
    # g++ is needed for the benchmark runner to compile and run the C++ tasks
    cc = shutil.which("g++") or shutil.which("clang++")
    if not cc:
        record("c++ compiler (g++)", False, "install MinGW-w64 (win) or build-essential (linux)")
        return
    try:
        out = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=20)
        record("c++ compiler (g++)", True, out.stdout.splitlines()[0] if out.stdout else cc)
    except Exception as e:
        record("c++ compiler (g++)", False, str(e))


def check_ollama_model():
    if not shutil.which("ollama"):
        record("ollama installed", False, "install from ollama.com")
        return False
    record("ollama installed", True)
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30)
        have = "deepseek-coder" in out.stdout
        record("model pulled", have, "run: ollama pull deepseek-coder:1.3b-base" if not have else "deepseek-coder:1.3b-base")
        return have
    except Exception as e:
        record("model pulled", False, str(e))
        return False


def check_generation():
    try:
        import ollama
    except Exception:
        record("local generation", False, "ollama python package missing")
        return
    try:
        resp = ollama.generate(
            model="deepseek-coder:1.3b-base",
            prompt="def add(a, b):\n",
            options={"temperature": 0.0, "num_predict": 40},
        )
        text = resp.get("response", "")
        record("local generation", "return" in text, text.strip()[:60] or "empty output")
    except Exception as e:
        record("local generation", False, str(e).splitlines()[0])


def main():
    print("checking setup\n")
    check_python()
    check_imports()
    check_cppcheck()
    check_compiler()
    if check_ollama_model():
        check_generation()
    else:
        record("local generation", False, "skipped, model not pulled")

    passed = sum(1 for _, p, _ in results if p)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")

    m1_keys = ["python 3.10+", "ollama installed", "model pulled", "local generation"]
    m1 = all(p for n, p, _ in results if n in m1_keys)
    if m1:
        print("M1 complete")
    else:
        print("M1 not yet, fix the FAIL lines above")
    print("paste this whole output into lab_log.md, fails included")


if __name__ == "__main__":
    main()
