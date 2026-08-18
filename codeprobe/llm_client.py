"""LLM provider abstraction for CodeProbe."""

from __future__ import annotations

import os
import re
import time

from dotenv import load_dotenv

load_dotenv()


def _get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _extract_code(text: str) -> str:
    """
    Extract executable source code from an LLM response.

    Handles:
    - plain source code
    - complete fenced code blocks
    - incomplete/truncated fenced code blocks
    - explanations before a code block
    """
    text = text.strip()

    if not text:
        return ""

    # First, try a complete fenced code block.
    fenced_blocks = re.findall(
        r"```(?:python|py|cpp|c\+\+|c)?\s*\n?(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fenced_blocks:
        return fenced_blocks[0].strip()

    # If the model started a fenced code block but the response
    # was truncated before the closing ```, keep everything after
    # the opening fence.
    incomplete_block = re.search(
        r"```(?:python|py|cpp|c\+\+|c)?\s*\n?(.*)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if incomplete_block:
        return incomplete_block.group(1).strip()

    # No Markdown fence: assume the response is already source code.
    return text


def generate_completion(
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> str:
    provider = os.getenv("LLM_PROVIDER", "replicate").strip().lower()

    if provider == "replicate":
        raw_output = _generate_replicate(
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

    elif provider == "deepseek":
        raw_output = _generate_deepseek(
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. "
            "Use 'replicate' or 'deepseek'."
        )

    return _extract_code(raw_output)


def _generate_replicate(
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> str:
    import replicate

    model = os.getenv(
        "REPLICATE_MODEL",
        "deepseek-ai/deepseek-v3",
    )

    max_retries = 3

    for attempt in range(1, max_retries + 1):
        try:
            output = replicate.run(
                model,
                input={
                    "prompt": prompt,
                    "max_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                },
            )

            if isinstance(output, str):
                return output.rstrip()

            return "".join(str(item) for item in output).rstrip()

        except Exception as exc:
            if attempt == max_retries:
                raise

            wait_seconds = attempt * 3

            print(
                f"[WARN] Replicate request failed "
                f"(attempt {attempt}/{max_retries}): {exc}"
            )
            print(f"[INFO] Retrying in {wait_seconds} seconds...")

            time.sleep(wait_seconds)

    raise RuntimeError("Replicate generation failed unexpectedly.")


def _generate_deepseek(
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> str:
    from openai import OpenAI

    api_key = _get_required_env("DEEPSEEK_API_KEY")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    model = os.getenv(
        "DEEPSEEK_MODEL",
        "deepseek-chat",
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )

    return response.choices[0].message.content.rstrip()