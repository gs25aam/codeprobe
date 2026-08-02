# codeprobe

MSc project repo for comparing zero-shot, RAG, and fine-tuned code generation on a small open model.

## Quick start

1. Create the environment and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Pull the local model:

```powershell
ollama pull deepseek-coder:1.3b-base
```

3. Check the machine:

```powershell
python verify_setup.py
```

4. Run a baseline sample:

```powershell
python pipelines/run_baseline.py --benchmark humaneval --limit 1
```

## Notes

- Python and C++ benchmark loading is in `evaluation/benchmarks.py`.
- The runner uses FAISS retrieval when the embedding stack is available, then falls back to a keyword index.
- The current branch still needs the finetune pipeline and a fuller result set.
