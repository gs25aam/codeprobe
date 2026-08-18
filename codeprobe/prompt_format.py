"""
One canonical prompt format, imported by both training and evaluation.

The previous adapter underperformed the base model partly because the two sides
disagreed: training data was raw source code with no instruction markers, while
evaluation prompted with "### Instruction: / ### Problem: / ### Response:".
A model cannot follow a format it never saw.

The format here is DeepSeek-Coder's own instruction template, taken from the
chat_template shipped with deepseek-ai/deepseek-coder-1.3b-instruct, so the
adapter is trained the way the model family expects to be addressed.

Keep training and evaluation importing this module rather than writing the
strings out again, so they cannot drift apart a second time.
"""

from __future__ import annotations

# Verbatim from the instruct model's chat_template.
SYSTEM_PROMPT = (
    "You are an AI programming assistant, utilizing the Deepseek Coder model, "
    "developed by Deepseek Company, and you only answer questions related to "
    "computer science. For politically sensitive questions, security and "
    "privacy issues, and other non-computer science questions, you will refuse "
    "to answer"
)

# End-of-turn marker. Already present in the base tokenizer vocabulary as id
# 32021, so no embedding resize is needed. Training on it is what teaches the
# model to stop instead of starting a fresh instruction block.
EOT_TOKEN = "<|EOT|>"


def build_instruction_prompt(problem: str) -> str:
    """The prompt fed to the model at inference time, ending ready for output."""
    return (
        f"{SYSTEM_PROMPT}\n"
        f"### Instruction:\n"
        f"{problem.strip()}\n"
        f"### Response:\n"
    )


def build_training_text(problem: str, solution: str) -> str:
    """A full training example: the same prompt plus the answer and terminator."""
    return build_instruction_prompt(problem) + solution.strip() + "\n" + EOT_TOKEN
