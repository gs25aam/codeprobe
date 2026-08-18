import os
import sys
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "deepseek-ai/deepseek-coder-1.3b-base"

# Resolve the adapter path relative to this app.py file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompt_format import EOT_TOKEN, build_instruction_prompt

# Defaults to the retrained adapter. The original one was trained on scraped
# source files rather than instructions and scored below the base model, so it
# must not be what the demo serves. Override with CODEPROBE_ADAPTER.
ADAPTER_NAME = os.getenv("CODEPROBE_ADAPTER", "qlora_deepseek_coder_1.3b_v3")
ADAPTER_PATH = PROJECT_ROOT / "models" / ADAPTER_NAME


# ============================================================
# DEVICE
# ============================================================

# Nvidia first, then Apple Silicon, then CPU. The mps branch keeps the demo
# responsive on a Mac instead of dropping to fp32 on the CPU.
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

print("=" * 60)
print("AI CODE GENERATOR")
print("=" * 60)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Adapter path:", ADAPTER_PATH)
print("=" * 60)


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="AI Code Generator",
    description="AI Code Generation using DeepSeek-Coder + QLoRA",
    version="1.0",
)

# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# CHECK ADAPTER
# ============================================================

if not ADAPTER_PATH.exists():
    print()
    print("WARNING: QLoRA adapter was not found.")
    print("Expected location:")
    print(ADAPTER_PATH)
    print()


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

# The adapter is trained to end an answer with <|EOT|>, which is a different id
# from the base tokenizer's default eos. Without this the model signals that it
# has finished, generation ignores it, and the reply decays into repeated
# characters.
tokenizer.eos_token = EOT_TOKEN
tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("Loading base model...")

if DEVICE == "cuda":

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
        device_map={"": "cuda:0"},
    )

else:

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
    )

    base_model.to("cpu")


# ============================================================
# LOAD QLORA ADAPTER
# ============================================================

print("Loading QLoRA adapter...")

if not ADAPTER_PATH.exists():
    raise FileNotFoundError(
        f"QLoRA adapter not found at:\n{ADAPTER_PATH}\n\n"
        "Copy the trained adapter from Colab into the "
        "models/qlora_deepseek_coder_1.3b folder."
    )

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_PATH),
)

model.eval()

print("=" * 60)
print("AI CODE GENERATOR MODEL READY")
print("=" * 60)

print("Model device:", next(model.parameters()).device)

print("=" * 60)


# ============================================================
# REQUEST MODEL
# ============================================================

class CodeRequest(BaseModel):

    question: str
    language: str = "Python"


# ============================================================
# STRATEGY VARIANTS
# ============================================================

# The three ways the same base model can be asked the same question. The only
# differences are whether the QLoRA adapter is active and how the question is
# framed, so a side-by-side answer isolates what fine-tuning actually changed.
STRATEGIES = {
    "plain": {
        "label": "Plain (base model)",
        "adapter": False,
        "instruction_format": False,
        "note": "Base DeepSeek-Coder 1.3B, question passed straight through.",
    },
    "zero_shot": {
        "label": "Zero-shot (instructed)",
        "adapter": False,
        "instruction_format": True,
        "note": "Same base model, wrapped in the instruction template.",
    },
    "qlora": {
        "label": "QLoRA fine-tuned",
        "adapter": True,
        "instruction_format": True,
        "note": "Same base model plus the LoRA adapter, same template.",
    },
}


def _build_variant_prompt(question: str, language_name: str, instruction_format: bool) -> str:
    if instruction_format:
        return build_instruction_prompt(
            f"Write a complete and correct {language_name} function for the "
            f"following problem.\n\n{question}"
        )

    # Plain completion style: no template at all, which is how a base model is
    # normally used before any instruction tuning.
    return f"# {language_name}\n# {question}\n"


def _generate_with(prompt: str, use_adapter: bool, max_new_tokens: int = 160) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    model_device = next(model.parameters()).device
    inputs = {key: value.to(model_device) for key, value in inputs.items()}

    def _run() -> str:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True)

    if use_adapter:
        raw = _run()
    else:
        # One model serves both arms. disable_adapter() switches the LoRA
        # weights off in place, so the comparison is against the identical base
        # weights rather than a separately loaded model.
        with model.disable_adapter():
            raw = _run()

    return clean_generated_code(raw)


# ============================================================
# CLEAN GENERATED CODE
# ============================================================

def clean_generated_code(text: str) -> str:

    text = text.strip()

    # Cut the run-on tail before anything else. The model does not reliably emit
    # its stop token, so it writes the answer and then keeps going: sometimes a
    # repeated character run, sometimes a second draft or prose. Both are
    # handled by the same helpers the evaluation runner uses, so the demo and
    # the measured results behave identically.
    from evaluation.runner import _strip_degenerate_tail
    from evaluation.sandbox import keep_definitions_only, longest_parseable_python

    text = _strip_degenerate_tail(text)

    # Remove markdown code fences.
    text = text.replace("```python", "")
    text = text.replace("```Python", "")
    text = text.replace("```cpp", "")
    text = text.replace("```c++", "")
    text = text.replace("```C++", "")
    text = text.replace("```", "")

    # If the model starts generating another training example,
    # stop before that example.
    stop_markers = [
        "### Instruction:",
        "### Problem:",
        "### Response:",
        "### Instruction",
        "### Problem",
        "### Response",
        "Question:",
        "QUESTION:",
        "LANGUAGE:",
    ]

    for marker in stop_markers:
        if marker in text:
            text = text.split(marker, 1)[0]

    # Remove common explanation sections.
    explanation_markers = [
        "\nExplanation:",
        "\nEXPLANATION:",
        "\nSolution:",
        "\nSOLUTION:",
        "\nOutput:",
        "\nOUTPUT:",
    ]

    for marker in explanation_markers:
        if marker in text:
            text = text.split(marker, 1)[0]

    text = text.strip()

    # Finally, keep only the leading run of lines that still parses. Trailing
    # prose is often syntactically valid on its own, so the marker lists above
    # cannot catch every case. Non-Python output is returned unchanged.
    if text and not text.lstrip().startswith("#include"):
        text = longest_parseable_python(text)
        # Drop loose top-level statements the model appended after answering.
        text = keep_definitions_only(text)

    return text.strip()


# ============================================================
# GENERATE CODE
# ============================================================

def generate_code(question: str, language: str) -> str:

    if not question.strip():
        raise ValueError("Coding question cannot be empty.")

    language = language.strip()

    if language.lower() not in ["python", "c++", "cpp"]:
        raise ValueError(
            "Supported languages are Python and C++."
        )

    if language.lower() in ["cpp", "c++"]:
        language_name = "C++"
    else:
        language_name = "Python"

    # Built from the shared template so the demo prompts the adapter exactly
    # the way it was trained. The previous prompt added a "### Problem:"
    # section that appears in no training data.
    prompt = build_instruction_prompt(
        f"Write a complete and correct {language_name} function for the "
        f"following problem.\n\n{question}"
    )

    # Move inputs to the same device as the model.
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    model_device = next(model.parameters()).device
    inputs = {key: value.to(model_device) for key, value in inputs.items()}

    print("Starting code generation...")

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    print("Code generation finished.")

    # Decode only newly generated tokens.
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    generated = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return clean_generated_code(generated)


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "status": "online",
        "message": "AI Code Generator API is running",
        "model": BASE_MODEL,
        "adapter": "QLoRA",
        "device": DEVICE,
    }


# ============================================================
# CODE GENERATION ENDPOINT
# ============================================================

@app.post("/generate")
def generate(request: CodeRequest):

    try:

        result = generate_code(
            request.question,
            request.language,
        )

        return {
            "question": request.question,
            "language": request.language,
            "code": result,
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@app.post("/compare")
def compare(request: CodeRequest):
    """
    Answer the same question three ways and return all of them.

    Every variant uses the same base weights on the same device, so the only
    thing that varies is the adapter and the prompt template. That is what
    makes the comparison meaningful rather than three unrelated models.
    """
    import time

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Coding question cannot be empty.")

    language = request.language.strip().lower()
    if language not in ["python", "c++", "cpp"]:
        raise HTTPException(
            status_code=400,
            detail="Supported languages are Python and C++.",
        )

    language_name = "C++" if language in ["cpp", "c++"] else "Python"

    results = []

    for key, config in STRATEGIES.items():
        prompt = _build_variant_prompt(
            question,
            language_name,
            config["instruction_format"],
        )

        started = time.time()
        try:
            code = _generate_with(prompt, use_adapter=config["adapter"])
            error = None
        except Exception as exc:  # one arm failing should not lose the others
            code = ""
            error = str(exc)

        results.append(
            {
                "id": key,
                "label": config["label"],
                "note": config["note"],
                "uses_adapter": config["adapter"],
                "code": code,
                "error": error,
                "seconds": round(time.time() - started, 1),
            }
        )

    return {
        "question": question,
        "language": language_name,
        "base_model": BASE_MODEL,
        "adapter": ADAPTER_NAME,
        "results": results,
    }