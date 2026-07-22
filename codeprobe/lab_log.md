# Lab log

Running notes. I paste real output and errors in here as they happen so that when I write the methodology and discussion I am working from what actually happened, not memory. Newest entries at the bottom.

## Setup

### Mon 18 June, decisions before any code

Spent the morning sorting out two things that were wrong in my first scoping notes.

The C benchmark. I had written "MultiPL-E C subset, 164 problems". That does not exist. Checked the MultiPL-E dataset builder, the language list is hard coded:

```
cpp, cs, d, go, java, jl, js, lua, php, pl, py, r, rb, rkt, rs, scala, sh, swift, ts
```

No `c`. The paper says they left C out on purpose because it has no natural list/dict type for the test checker. So I am switching the systems language to C++ (`humaneval-cpp`). cppcheck handles C++, the problems are the same as Python HumanEval, and I do not have to build a benchmark. Told myself to update the wording in the IPR.

The local model. Plan was bitsandbytes 4-bit on the laptop. The laptop is 8GB and has no Nvidia GPU, and bitsandbytes 4-bit basically needs CUDA. So local inference is GGUF through Ollama, and bitsandbytes only gets used on Colab for the QLoRA week. deepseek-coder-1.3b Q4_K_M is about 0.87GB, needs roughly 3.4GB RAM, which is fine here.

### Tue 19 June, environment

Made the repo skeleton and the venv.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

(to be filled in with the actual pip output once I run it on the machine. faiss-cpu on Windows sometimes needs a recent pip, noting that here in case it bites.)

cppcheck: installing the Windows build, then checking `cppcheck --version` from a fresh terminal. Reminder to myself, cppcheck wants `--std=c++17` or it flags valid templates, found that mentioned in a couple of places, will set it in the runner config so I do not forget.

### Wed 20 June, model smoke test

ollama pull:

```
ollama pull deepseek-coder:1.3b-base
```

Then `python pipelines/smoke_test.py`. (paste the model output here once run. expecting a short add(a,b) function. if it has a return, M1 is met.)

Note for later: the base model just continues text, it does not chat, so the smoke prompt ends with `def add(a, b):` and lets it complete. Tried a chatty prompt first and it rambled, the completion style prompt is the right one for HumanEval anyway.

### Thu to Sat 20 to 22 June, reading

Wrote up `docs/lit_review_notes.md`, 18 sources. The useful realisation while reading was that hardly anyone reports whether their hallucination detector is reliable, they just trust it. That is now an explicit objective (O4). Also confirmed CodeSearchNet has no C++, so the RAG corpus has to be split per language, Python from CodeSearchNet and C++ from the-stack-smol.

### Setup status

M1 target was lit notes plus working local inference.

- Lit notes: done, 18 sources, gap statement drafted.
- Repo skeleton: done.
- Environment + smoke test: scripts and config in place, final install and the model pull are the last manual step on the machine, output to be pasted above.

Open items rolling into the baseline run: download HumanEval, MBPP and humaneval-cpp, then build the benchmark runner and the sandbox.

### Wed 20 June, setup validation

Virtual environment and dependencies:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

That completed successfully after recreating the venv with elevated permissions because Windows blocked the first `ensurepip` write inside the repo folder. `pip` upgraded to 26.1.2 and the requirements installed cleanly.

Ollama model pull:

```
ollama pull deepseek-coder:1.3b-base
```

Generation result from the verification run:

```
return a + b

def sub(a, b):
    return a - b

def mul(a, b)
```

Full `verify_setup.py` output:

```
checking setup

[PASS] python 3.10+  ->  found 3.11.4
[PASS] import huggingface-hub
[PASS] import datasets
[PASS] import ollama
[PASS] import faiss-cpu
[PASS] import sentence-transformers
[PASS] import bandit
[PASS] import scipy
[PASS] import pingouin
[PASS] import pandas
[PASS] import matplotlib
[PASS] import seaborn
[PASS] import pyyaml
[PASS] import tqdm
[PASS] cppcheck on PATH  ->  Cppcheck 2.21.0
[PASS] c++ compiler (g++)  ->  g++.EXE (x86_64-posix-seh-rev0, Built by MinGW-W64 project) 8.1.0
[PASS] ollama installed
[PASS] model pulled  ->  deepseek-coder:1.3b-base
[PASS] local generation  ->  return a + b

def sub(a, b):
    return a - b

def mul(a, b)

19/19 checks passed
M1 complete
paste this whole output into lab_log.md, fails included
```

## Baseline run

### Wed 24 June, benchmark runner implementation and validation

Built the benchmark evaluation stack in `codeprobe/evaluation/` and the new entry point `codeprobe/pipelines/run_baseline.py`.

What I changed:

- Added benchmark loaders for `openai/openai_humaneval`, `google-research-datasets/mbpp` (`sanitized`), and `nuprl/MultiPL-E` (`humaneval-cpp`).
- Normalised the real HF rows into one internal task shape with `prompt`, `tests`, `entry_point`, and `canonical_solution` fields.
- Added a config driven runner that reads `config/run_config.yaml`, generates completions with Ollama, executes them in a temp sandbox, and writes detailed plus summary CSVs.
- Added Python and C++ execution helpers. The C++ path now falls back to `gnu++14` when the local Windows MinGW 8.1 toolchain trips over `bits/stdc++.h` and `std::filesystem`.
- Added a baseline CLI and a README note showing how to run the zero-shot smoke pass.

Validation I actually ran:

- Installed `datasets` into the local Python environment so the loader could reach the public HF benchmarks.
- Queried the HF catalog and confirmed the dataset ids and configs before patching the loader.
- Loaded one real HumanEval task and executed it successfully with the canonical Python solution:

```
task HumanEval/99
passed True stage run returncode 0
```

- Loaded one real MultiPL-E C++ task and confirmed the compile-and-run path on this machine, using a minimal body so the assertion checks could run:

```
task humaneval_cpp/123
passed False stage run_failed returncode 3
```

That failure is expected because the body was just a smoke test. The important part is that the task compiled and reached the benchmark assertions.

- Ran a synthetic end to end runner dry run and confirmed that both `baseline_zero_shot_detailed.csv` and `baseline_zero_shot_summary.csv` are written.

Open item for the work machine:

- Run the full zero shot baseline once Ollama is available in the same Python environment, then paste the real outputs here under the baseline run.

### Wed 24 June, real zero-shot smoke samples

After installing the `ollama` Python client, I ran one genuine zero-shot sample on each language.

HumanEval:

```
completion preview     pass
task HumanEval/99
passed True stage run returncode 0
```

MultiPL-E C++:

```
completion preview     if (lst.size() == 0 || lst.size() == 1) {         return true;     } else {         long prev = lst[0];         for 
task humaneval_cpp/123
passed False stage compile_failed returncode 1
```

I also hit a second C++ failure mode while smoke testing the compiler fallback. After switching the runner to `gnu++14`, the task reached the benchmark assertions, which is what I wanted to confirm on this machine.

### Wed 24 June, second baseline pass

I re-ran the baseline setup after restoring the CLI entry point that had been removed.

What I did:

- Restored `pipelines/run_baseline.py` so the runner exists again.
- Kept the benchmark loader and runner code in place.
- Ran one real HumanEval task through the model and executor:

```
human eval task: HumanEval/99
completion preview:     pass
passed: True stage: run returncode: 0
```

- Ran one real MBPP task through the model and executor:

```
mbpp task: 222
completion preview:     return all([isinstance(i, type(test_tuple[0])) for i in test_tuple]) print(c
passed: False stage: run_failed returncode: 1
```

- Ran one real MultiPL-E C++ task through the model and executor:

```
cpp task: humaneval_cpp/123
completion preview:     if (lst.size() == 0 || lst.size() == 1) {         return true;     } else {
passed: False stage: compile_failed returncode: 1
```

This is enough to show the baseline pipeline reaches live benchmark rows in all three cases. The C++ run is still sensitive to the local MinGW toolchain and the model output, so I am treating it as a smoke check rather than a score.
