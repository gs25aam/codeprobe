"""
QLoRA fine-tuning pipeline for DeepSeek-Coder 1.3B.

Designed to run on a CUDA-enabled Google Colab GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompt_format import EOT_TOKEN


MODEL_NAME = "deepseek-ai/deepseek-coder-1.3b-base"

# Built by pipelines/finetune/prepare_mbpp_instructions.py. Replaces
# instruction_train.jsonl, whose answers were stdin scripts rather than the
# functions the benchmark scores.
DEFAULT_DATA = "data/finetune/mbpp_instruct_train.jsonl"
DEFAULT_VAL_DATA = "data/finetune/mbpp_instruct_val.jsonl"
DEFAULT_OUTPUT = "models/qlora_deepseek_coder_1.3b_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune DeepSeek-Coder 1.3B with QLoRA"
    )

    parser.add_argument(
        "--data",
        default=DEFAULT_DATA,
        help="Path to JSONL training data",
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT,
        help="Directory for the LoRA adapter",
    )

    parser.add_argument(
        "--val-data",
        default=DEFAULT_VAL_DATA,
        help="Path to JSONL validation data, used to watch for overfitting",
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=16,
        help="LoRA rank. alpha is set to 2x this.",
    )

    parser.add_argument(
        # Two epochs, not three. On a set this small the guidance is 1-2, and
        # the previous run did 3 over 200 rows.
        "--epochs",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        # 127 examples at accumulation 16 is only 8 optimiser steps per epoch,
        # too few for the adapter to learn anything. 4 gives ~32 per epoch.
        "--gradient-accumulation",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
    )

    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--save-steps",
        type=int,
        default=100,
    )

    return parser.parse_args()


def check_environment() -> None:
    print("Checking training environment...")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected.\n"
            "This QLoRA training script requires "
            "a CUDA-enabled GPU such as Google Colab T4."
        )

    print("CUDA available: YES")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print()


def load_training_dataset(data_path: str, label: str = "Training"):
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {path}\n"
            "Run: python pipelines/finetune/prepare_mbpp_instructions.py"
        )

    dataset = load_dataset(
        "json",
        data_files=str(path),
        split="train",
    )

    if len(dataset) == 0:
        raise ValueError(
            "Training dataset is empty."
        )

    required = {"prompt", "completion"}
    if not required.issubset(dataset.column_names):
        raise ValueError(
            "Training dataset must contain 'prompt' and 'completion' columns."
        )

    # Keeping only prompt and completion makes this a prompt-completion dataset,
    # which is what tells TRL to mask the prompt tokens out of the loss. With a
    # single 'text' column the model is also trained to reproduce the
    # instruction, which wastes capacity on a 127 example set.
    dataset = dataset.select_columns(["prompt", "completion"])

    print(f"{label} examples: {len(dataset)}")
    print(f"Dataset columns: {dataset.column_names}")
    print()

    return dataset


def build_quantization_config() -> BitsAndBytesConfig:
    """
    Configure 4-bit NF4 quantization for QLoRA.
    """

    compute_dtype = torch.bfloat16

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config(rank: int = 16) -> LoraConfig:
    """
    Configure LoRA adapters for DeepSeek-Coder.

    Targets every linear layer, not just attention. The QLoRA paper's finding is
    that adapting all linear layers is what closes the gap to full fine-tuning,
    and that coverage matters more than rank: the MLP projections carry most of
    the model's reasoning, so leaving them frozen limits how much a code task
    can actually change.

    The first adapter targeted q/k/v/o only.
    """

    return LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            # attention
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            # MLP, missing from the first run
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def build_training_config(
    output_dir: str,
    args: argparse.Namespace,
) -> SFTConfig:

    return SFTConfig(
        output_dir=output_dir,

        num_train_epochs=args.epochs,

        per_device_train_batch_size=args.batch_size,

        gradient_accumulation_steps=args.gradient_accumulation,

        learning_rate=args.learning_rate,

        logging_steps=1,

        save_steps=args.save_steps,

        save_total_limit=2,

        gradient_checkpointing=True,

        optim="paged_adamw_32bit",

        lr_scheduler_type="cosine",

        # TRL 1.x dropped warmup_ratio in favour of an explicit step count.
        warmup_steps=5,

        weight_decay=0.0,

        # Watch validation loss so overfitting on a small set is visible rather
        # than discovered later in the benchmark scores.
        eval_strategy="epoch",

        # Masks the prompt out of the loss, so only the answer is trained on.
        completion_only_loss=True,

        bf16=True,

        fp16=False,

        max_length=args.max_seq_length,

        report_to="none",

        remove_unused_columns=False,
    )


def save_run_metadata(
    output_dir: str,
    args: argparse.Namespace,
    dataset_size: int,
) -> None:

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "model": MODEL_NAME,
        "method": "QLoRA",
        "bits": 4,
        "quantization": "NF4",
        "double_quantization": True,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "save_steps": args.save_steps,
        "dataset": args.data,
        "dataset_size": dataset_size,
    }

    metadata_path = output_path / "run_metadata.json"

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            metadata,
            handle,
            indent=2,
        )

    print(
        f"Metadata saved: {metadata_path}"
    )


def main() -> int:

    args = parse_args()

    print("=" * 60)
    print("DeepSeek-Coder 1.3B QLoRA Training")
    print("=" * 60)
    print()

    check_environment()

    print("Loading instruction dataset...")

    dataset = load_training_dataset(
        args.data
    )

    eval_dataset = None
    if args.val_data and Path(args.val_data).exists():
        eval_dataset = load_training_dataset(args.val_data, label="Validation")

    print(
        "Building 4-bit quantization configuration..."
    )

    quantization_config = (
        build_quantization_config()
    )

    print("Building LoRA configuration...")

    lora_config = build_lora_config(args.rank)

    print(
        "Building training configuration..."
    )

    training_config = build_training_config(
        args.output_dir,
        args,
    )

    print()
    print("Training configuration")
    print("-" * 40)

    print(
        f"Model:                 {MODEL_NAME}"
    )

    print("Method:                QLoRA")

    print("Quantization:          4-bit NF4")

    print("LoRA r:                8")

    print("LoRA alpha:            16")

    print(
        f"Epochs:                {args.epochs}"
    )

    print(
        f"Batch size:            {args.batch_size}"
    )

    print(
        f"Gradient accumulation: {args.gradient_accumulation}"
    )

    print(
        f"Learning rate:         {args.learning_rate}"
    )

    print(
        f"Max sequence length:   {args.max_seq_length}"
    )

    print(
        f"Dataset:               {args.data}"
    )

    print(
        f"Dataset size:          {len(dataset)}"
    )

    print()

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    # Train the model to finish a turn with <|EOT|>, the marker DeepSeek-Coder's
    # own instruct model uses. It is already token 32021 in the base vocabulary,
    # so no embedding resize is needed. The first adapter had no terminator at
    # all, which is why it ran on into a fresh "### Instruction:" block instead
    # of stopping after the answer.
    tokenizer.eos_token = EOT_TOKEN

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Tokenizer loaded. eos={tokenizer.eos_token!r} id={tokenizer.eos_token_id}")

    print()

    print("Loading quantized base model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Base model loaded.")

    print()

    print("Creating SFT trainer...")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_config,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
    )

    print(
        "Trainer created successfully."
    )

    print()

    print("=" * 60)
    print("STARTING QLoRA TRAINING")
    print("=" * 60)
    print()

    trainer.train()

    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print()

    trainer.save_model(
        args.output_dir
    )

    tokenizer.save_pretrained(
        args.output_dir
    )

    save_run_metadata(
        args.output_dir,
        args,
        len(dataset),
    )

    print()

    print(
        f"Adapter saved to: {args.output_dir}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())