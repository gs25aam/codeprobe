# CodeProbe

Evaluates three code-generation strategies on one small model, so any difference
between them is attributable to the strategy rather than to a different model.

- **base_local** — DeepSeek-Coder 1.3B with no adapter, the control
- **finetune** — the same model plus a QLoRA adapter
- **zero_shot / rag** — the same model again, or a hosted API if you configure one

Each generated sample is executed in a sandbox, scored with the unbiased
`pass@k` estimator, and scanned by Bandit (Python) or cppcheck (C++).

---

## 1. Install

From the folder containing `setup.bat`:

```powershell
.\setup.bat
```

That is the whole install. It detects your hardware, installs the matching
PyTorch build, pulls the base model, and verifies the result.

**Use `setup.bat`, not `setup.ps1` directly.** Windows blocks unsigned
PowerShell scripts under `Restricted` or `AllSigned` execution policies, and the
error it prints complains about a missing digital signature rather than about
the policy. The launcher unblocks the extracted files and runs setup with the
policy bypassed for that one process. Nothing about your machine changes.

macOS and Linux:

```bash
./setup.sh
```

### Before you start

| | |
|---|---|
| **Put it on a short path** | `D:\codeprobe` or `C:\CodeProbe`. Windows caps paths at 260 characters and pip nests deeply. |
| **Keep it out of OneDrive** | OneDrive tries to sync the ~30,000 files pip writes, which makes install crawl and can lock files mid-write. |
| **Do not interrupt it** | First run takes 20–40 minutes and is silent for long stretches. Ctrl+C during the pip stage corrupts the environment. |
| **Disk space** | About 8 GB: torch, the base model, and the environment. |

### Useful flags

```powershell
.\setup.bat -Force               # rebuild the virtual environment
.\setup.bat -SkipModelDownload   # skip the 2.7 GB base model
.\setup.bat -SkipOllama          # skip Ollama and the GGUF model
.\setup.bat -SkipTraining        # never train, even if no adapter is present
.\setup.bat -WithRecorder        # also install the Playwright browser
.\setup.bat -CpuOnly             # force the CPU build of torch
```

---

## 2. Where the data lives

```
codeprobe/
├── data/finetune/
│   ├── mbpp_instruct_train.jsonl     127 training examples
│   └── mbpp_instruct_val.jsonl        43 validation examples
├── models/
│   └── qlora_deepseek_coder_1.3b_v3/  the trained adapter, ~29 MB
├── results_v3/                        evaluation output, created on first run
└── config/run_config.yaml             benchmark and sampling settings
```

Benchmark tasks themselves are **not** stored in the repository. They are
downloaded from Hugging Face on first use and cached in `~/.cache/huggingface`:

| Benchmark | Dataset | Split used |
|---|---|---|
| `mbpp_subset` | `google-research-datasets/mbpp` (sanitized) | `test` |
| `humaneval` | `openai/openai_humaneval` | `test` |
| `humaneval_cpp` | `nuprl/MultiPL-E` (humaneval-cpp) | `test` |

### Training data format

Each line of the training file is one instruction and its answer:

```json
{
  "prompt": "<system prompt>\n### Instruction:\n...\n### Response:\n",
  "completion": "def check_type(test_tuple):\n  ...\n<|EOT|>",
  "task_id": "11",
  "split": "train"
}
```

Three details matter and are easy to get wrong:

1. **`prompt` and `completion` are separate fields.** That tells TRL to mask the
   prompt out of the loss, so the model is trained to produce answers rather
   than to memorise instructions.
2. **`completion` ends with `<|EOT|>`.** This is DeepSeek-Coder's end-of-turn
   token. Without it in the labels the model never learns to stop and runs on
   into unrelated text.
3. **The prompt uses DeepSeek-Coder's own template**, built by
   `prompt_format.py`. Training and evaluation both import that module so the
   two cannot drift apart.

---

## 3. Training

### Rebuild the dataset

```powershell
cd codeprobe
.\.venv\Scripts\Activate.ps1
python pipelines/finetune/prepare_mbpp_instructions.py
```

This reads MBPP's `train` and `prompt` splits, formats them, and writes the two
JSONL files above. **Evaluation uses the `test` split, which this never touches**,
so there is no leakage between training and scoring.

### Train the adapter

```powershell
python pipelines/finetune/train_qlora.py --epochs 2 --rank 16 --output-dir models/qlora_deepseek_coder_1.3b_v3
```

Takes about three minutes on a modern GPU. Requires CUDA: the 4-bit quantisation
comes from bitsandbytes, which has no CPU path.

**You usually do not need to run this.** A trained adapter ships with the
project, and `setup.bat` only trains when one is missing. A machine with no GPU
can still run everything else.

### Configuration that matters

| Setting | Value | Why |
|---|---|---|
| Quantisation | 4-bit NF4 | this is what makes it QLoRA rather than LoRA |
| Rank / alpha | 16 / 32 | |
| Target modules | all 7 linear layers | attention only performs worse than no fine-tuning at all |
| Epochs | 2 | on 127 examples, more overfits |
| Loss | completion only | the instruction is masked out |

Validation loss is reported each epoch. If it rises while training loss falls,
reduce epochs.

### Training on your own data

Write a JSONL file with `prompt` and `completion` fields in the format above,
then point the trainer at it:

```powershell
python pipelines/finetune/train_qlora.py --data data/finetune/my_data.jsonl --val-data data/finetune/my_val.jsonl --output-dir models/my_adapter
$env:CODEPROBE_ADAPTER = "my_adapter"
```

`CODEPROBE_ADAPTER` selects which adapter the evaluation and the API serve, so
you can compare adapters without editing code.

---

## 4. Evaluation

```powershell
cd codeprobe
.\.venv\Scripts\Activate.ps1
$env:CODEPROBE_ADAPTER = "qlora_deepseek_coder_1.3b_v3"

python pipelines/run_baseline.py --strategy finetune   --benchmark mbpp_subset --limit 5 --output-dir results_v3
python pipelines/run_baseline.py --strategy base_local --benchmark mbpp_subset --limit 5 --output-dir results_v3

python analysis/statistical_analysis.py --dir results_v3
```

`--limit` is the number of tasks. Ten samples are drawn per task, so `--limit 5`
generates 50 samples per strategy and takes a few minutes on a GPU.

Two files are written per strategy: a detailed CSV with one row per sample, and
a summary CSV with the aggregates.

### Reading the numbers

`pass@1` and `pass@5` use the unbiased estimator from Chen et al. (2021),
`1 - C(n-c,k)/C(n,k)`, computed per task and averaged. All samples for a task are
drawn at the same temperature, because the estimator assumes independent draws
from one distribution.

The statistical comparison aggregates **per task, not per sample** — ten samples
of one problem are repeated measurements, not ten independent observations — and
it declines to report a p-value below six paired tasks, where any result would
be noise.

---

## 5. Demo

Two terminals:

```powershell
# terminal 1
cd codeprobe
.\.venv\Scripts\Activate.ps1
uvicorn backend.app:app --port 8000

# terminal 2
cd codeprobe\frontend
python -m http.server 8080
```

Then open:

- `http://127.0.0.1:8080/compare.html` — same question, three strategies side by side
- `http://127.0.0.1:8080/index.html` — single generation

First request takes about 80 seconds while the model loads, then a few seconds
per generation. Start the backend before you demo to anyone.

### Recording a video

```powershell
.\setup.bat -WithRecorder          # once, installs the browser
python frontend/record_demo.py     # with both servers running
```

Writes `demo_video/codeprobe-demo.mp4`.

---

## 6. Configuration

`.env` controls where `zero_shot` and `rag` get their completions:

```
LLM_PROVIDER=local
```

`local` runs everything on this machine, costs nothing, and keeps all four
strategies on the same model. Set it to `replicate` and supply
`REPLICATE_API_TOKEN` to use a hosted model instead. `finetune` and `base_local`
always run locally regardless.

`config/run_config.yaml` holds sampling settings, benchmark sizes and the C++
standard used by the sandbox.

---

## 7. Troubleshooting

**`setup.ps1 cannot be loaded ... not digitally signed`**
Execution policy. Use `.\setup.bat`, or
`powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

**`ModuleNotFoundError: No module named 'pip._vendor'`**
A previous run was interrupted while pip was upgrading itself. Run
`.\setup.bat -Force` to rebuild the environment. Newer versions detect this and
rebuild automatically.

**`[WinError 206] The filename or extension is too long`**
The path is too deep. Move the project to `D:\codeprobe` or `C:\CodeProbe`.

**Setup appears frozen with no output**
Normal. The torch download is 2.5 GB and prints nothing for several minutes.
Confirm progress by watching the environment grow:

```powershell
while ($true) { "{0:n0} MB" -f ((Get-ChildItem .\codeprobe\.venv -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum/1MB); sleep 15 }
```

**Install is extremely slow**
Check the project is not inside OneDrive, Dropbox or another synced folder.

**`ensurepip` traceback during venv creation**
Antivirus interfering with the new environment. Setup retries automatically with
`--without-pip` and bootstraps pip separately. If it still fails, exclude the
project folder from real-time scanning.

**`CUDA out of memory`, or generation is slow**
Something else is using the GPU. Check with `nvidia-smi`; the 1.3B model needs
about 3.5 GB free.

**Generated code has unrelated text after the answer**
Known behaviour. The adapter does not reliably emit its stop token, so output is
trimmed at scoring time: trailing text is cut, and only imports and definitions
are kept. Correctness results are unaffected, but "the model terminates cleanly"
is not a claim this project supports.

---

## 8. Layout

```
setup.bat / setup.ps1 / setup.sh   installers
codeprobe/
├── prompt_format.py               shared prompt template, imported by both sides
├── llm_client.py                  API providers for zero_shot and rag
├── verify_qlora.py                health check
├── config/run_config.yaml
├── evaluation/
│   ├── benchmarks.py              dataset loading and normalisation
│   ├── runner.py                  generation, scoring, pass@k
│   ├── sandbox.py                 subprocess execution, program assembly
│   └── security.py                Bandit and cppcheck
├── pipelines/
│   ├── run_baseline.py            evaluation entry point
│   └── finetune/                  dataset preparation and QLoRA training
├── analysis/                      statistics and strategy comparison
├── backend/app.py                 FastAPI demo server
├── frontend/                      demo UI and video recorder
├── data/finetune/                 training data
└── models/                        trained adapters
```
