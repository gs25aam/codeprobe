"""
QLoRA setup check. Run after setup.ps1 (Windows) or setup.sh (macOS/Linux):

    python verify_qlora.py

Checks torch, the accelerator, the adapter files, then actually loads the base
model + adapter and generates once. Prints a pass/fail list in the same style as
verify_setup.py. Read only, it writes nothing except the model cache.

Use --skip-generation to check imports and files without loading the model.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
# Which trained adapter to verify. setup.ps1 sets CODEPROBE_ADAPTER before
# calling this, and the runner and the API read the same variable, so all
# three agree on what is being served. Hardcoding the original name here made
# setup finish with "qlora not ready" on a correct install.
ADAPTER_NAME = os.getenv("CODEPROBE_ADAPTER", "qlora_deepseek_coder_1.3b_v3")
ADAPTER_PATH = PROJECT_ROOT / "models" / ADAPTER_NAME
BASE_MODEL = "deepseek-ai/deepseek-coder-1.3b-base"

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
        "torch": "torch",
        "transformers": "transformers",
        "peft": "peft",
        "accelerate": "accelerate",
    }
    ok = True
    for pip_name, mod in deps.items():
        try:
            module = __import__(mod)
            version = getattr(module, "__version__", "")
            record(f"import {pip_name}", True, version)
        except Exception as e:
            record(f"import {pip_name}", False, str(e).splitlines()[0])
            ok = False
    return ok


def resolve_device():
    """Pick the fastest available accelerator. Mirrors evaluation/runner.py."""
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def check_device():
    import torch

    device, dtype = resolve_device()

    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        free = torch.cuda.mem_get_info()[0] / (1024 ** 3)
        record("accelerator", True, f"cuda -> {name}, {total:.1f}GB total, {free:.1f}GB free")

        # The 1.3B base model needs roughly 2.7GB in fp16, plus room for the KV
        # cache. Warn early rather than dying inside from_pretrained.
        if free < 3.5:
            record(
                "free vram >= 3.5GB",
                False,
                f"only {free:.1f}GB free, close other GPU apps (check nvidia-smi)",
            )
        else:
            record("free vram >= 3.5GB", True, f"{free:.1f}GB free")

    elif device == "mps":
        record("accelerator", True, "mps -> Apple Silicon GPU")
    else:
        record(
            "accelerator",
            True,
            "cpu only, generation will be slow (minutes per sample)",
        )

    return device, dtype


def check_adapter_files():
    if not ADAPTER_PATH.exists():
        record(
            "adapter present",
            False,
            f"missing {ADAPTER_PATH}. Train it with: python pipelines/finetune/train_qlora.py --output-dir models/{ADAPTER_NAME}",
        )
        return False

    required = ["adapter_config.json", "adapter_model.safetensors"]
    missing = [f for f in required if not (ADAPTER_PATH / f).exists()]

    if missing:
        record("adapter present", False, f"missing files: {', '.join(missing)}")
        return False

    size_mb = (ADAPTER_PATH / "adapter_model.safetensors").stat().st_size / (1024 ** 2)
    record("adapter present", True, f"{ADAPTER_PATH.name}, {size_mb:.1f}MB")

    try:
        config = json.loads((ADAPTER_PATH / "adapter_config.json").read_text())
        base = config.get("base_model_name_or_path", "")
        record(
            "adapter base model matches",
            base == BASE_MODEL,
            base or "not recorded in adapter_config.json",
        )
        record(
            "lora config",
            True,
            f"r={config.get('r')}, alpha={config.get('lora_alpha')}, "
            f"targets={','.join(config.get('target_modules', []))}",
        )
    except Exception as e:
        record("adapter config readable", False, str(e).splitlines()[0])
        return False

    return True


def check_load_and_generate(device, dtype):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    try:
        started = time.time()
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        record("tokenizer loaded", True, f"{time.time() - started:.1f}s")
    except Exception as e:
        record("tokenizer loaded", False, str(e).splitlines()[0])
        return

    try:
        started = time.time()
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype)
        base_model.to(device)
        record("base model loaded", True, f"{BASE_MODEL}, {time.time() - started:.1f}s")
    except Exception as e:
        record("base model loaded", False, str(e).splitlines()[0])
        return

    try:
        started = time.time()
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
        model.eval()
        record("adapter applied", True, f"{time.time() - started:.1f}s")
    except Exception as e:
        record("adapter applied", False, str(e).splitlines()[0])
        return

    # Built from the shared template so this check prompts the adapter the way
    # it was trained. It previously wrote its own "### Problem:" variant, a
    # format that appears in no training data.
    from prompt_format import build_instruction_prompt

    prompt = build_instruction_prompt(
        "Write a complete and correct Python function for the following "
        "problem.\n\nWrite a function add(a, b) that returns the sum of a and b."
    )

    try:
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Mirror the runner: stop at a new instruction block rather than running
        # to max_new_tokens, so the timing below reflects a real benchmark
        # sample instead of a worst case that never happens.
        from evaluation.runner import LOCAL_STOP_MARKERS

        started = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stop_strings=list(LOCAL_STOP_MARKERS),
                tokenizer=tokenizer,
            )
        elapsed = time.time() - started

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        rate = len(new_tokens) / elapsed if elapsed > 0 else 0

        record(
            "qlora generation",
            "return" in text,
            f"{len(new_tokens)} tokens in {elapsed:.1f}s ({rate:.1f} tok/s)",
        )

        print()
        print("-" * 60)
        print("sample output:")
        print(text.strip()[:400])
        print("-" * 60)

        # Projection from the measured wall time of one real sample. Generation
        # stops at the end of the answer, so per-sample cost tracks answer
        # length rather than max_new_tokens.
        if elapsed > 0:
            print()
            print(f"one sample took {elapsed:.1f}s at {rate:.1f} tok/s")
            print(f"  5 tasks x 10 samples  = 50 samples   ~{elapsed * 50 / 60:.0f} min")
            print(f"150 tasks x 10 samples  = 1500 samples ~{elapsed * 1500 / 3600:.1f} hours")
            print("(plus a one-off model load, ~80s on a free GPU)")

    except Exception as e:
        record("qlora generation", False, str(e).splitlines()[0])


def main():
    parser = argparse.ArgumentParser(description="Verify the local QLoRA setup")
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Check imports and adapter files without loading the model",
    )
    args = parser.parse_args()

    print("checking qlora setup\n")

    check_python()

    if not check_imports():
        print("\ntorch stack missing, run setup.ps1 (Windows) or setup.sh (macOS/Linux)")
        return 1

    device, dtype = check_device()
    adapter_ok = check_adapter_files()

    if adapter_ok and not args.skip_generation:
        print()
        print(f"loading base model + adapter on {device}, this takes a moment...")
        print()
        check_load_and_generate(device, dtype)
    elif args.skip_generation:
        record("qlora generation", True, "skipped (--skip-generation)")

    passed = sum(1 for _, p, _ in results if p)
    total = len(results)
    print(f"\n{passed}/{total} checks passed")

    critical = ["import torch", "import transformers", "import peft", "adapter present"]
    ready = all(p for n, p, _ in results if n in critical)

    if ready and passed == total:
        print("qlora ready")
    elif ready:
        print("qlora usable, but review the FAIL lines above")
    else:
        print("qlora not ready, fix the FAIL lines above")

    print("paste this whole output into lab_log.md, fails included")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
