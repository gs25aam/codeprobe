# codeprobe

MSc project code for comparing three code generation strategies (zero-shot, RAG, QLoRA fine-tuning) on one small open model, across Python and C++, measuring correctness, security and hallucination.

Student: Gokul Selvaraj (24112493). Supervisor: Dr. Uchenna Ojiako. Module 7COM1039.

The full plan lives in `../Our_Data/Architecture.md`. This README is just enough to get the repo running.

## What runs where

My laptop is 8GB RAM with no dedicated GPU, so the split is:

- Local (this machine): development, the RAG index, security scans, statistics, writing, and small smoke tests. The model runs locally as a GGUF build through Ollama.
- Colab free (T4): QLoRA fine-tuning and the heavier generation batches. Results come back as CSV.

I tried loading the model in 4-bit with bitsandbytes locally first and it was not stable without CUDA, so local inference is GGUF only. bitsandbytes is only used on Colab.

## Setup (local)

1. Python 3.10. Make a virtual environment and install:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Install Ollama (https://ollama.com) and pull the model:

```
ollama pull deepseek-coder:1.3b-base
```

3. C++ toolchain: cppcheck from https://cppcheck.sourceforge.io for the security checks, and a C++ compiler to compile and run the generated code (MinGW-w64 / g++ on Windows, build-essential on Linux). Check `cppcheck --version` and `g++ --version`.

4. Smoke test the model:

```
python pipelines/smoke_test.py
```

If that prints a short Python function, local inference is working.

## Baseline runner

Once the benchmarks are available in the environment, run the baseline with:

```
python pipelines/run_baseline.py --benchmark all --limit 10
```

That runs the zero-shot smoke pass on HumanEval, the MBPP subset, and `humaneval-cpp`, then writes detailed and summary CSVs into `results/`.

## Setup check

Run these in order on the machine you are working on, then paste the real output into `lab_log.md` under setup.

1. `python -m venv .venv` then activate it (`\.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on mac/linux).
2. `pip install -r requirements.txt`
3. install Ollama, then `ollama pull deepseek-coder:1.3b-base`
4. install cppcheck and a C++ compiler (g++), check `cppcheck --version` and `g++ --version` (needed for the baseline runner, fine to do now).
5. `python verify_setup.py`

`verify_setup.py` is the check. It checks Python, the packages, Ollama, the model, and a real generation, and prints what is still missing. When it ends with "M1 complete", the setup check is done. Copy that output into `lab_log.md` so there is a record.

M1 is met when: the 18 source notes are in `docs/lit_review_notes.md` (done), the repo runs, and `verify_setup.py` passes.

## Layout

- `docs/lit_review_notes.md` reading notes, the gap statement comes out of here.
- `lab_log.md` running log of what I actually ran, with real output and errors pasted in. This is tracked on purpose, it is the record I show the supervisor of how the project started and how the evaluation was run. Only genuinely large files (model weights, downloaded benchmarks, raw generation dumps) and secrets are kept out, see `.gitignore`.
- `config/run_config.yaml` the single config that drives the runs.
- `pipelines/` zero-shot, RAG, fine-tuning, and the smoke test.
- `evaluation/` the runner, sandbox, Bandit and cppcheck wrappers, hallucination checks.
- `results/` raw_results.csv goes here.
- `analysis/` the statistics.

## Reproducibility

Seeds are fixed in `config/run_config.yaml`. Benchmarks are pinned before any runs so the comparison stays fair.
