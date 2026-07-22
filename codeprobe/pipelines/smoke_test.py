"""
W1 smoke test. Checks the local GGUF model answers a trivial prompt through Ollama.
If this prints a short function, local inference works and M1 is met.

Run: python pipelines/smoke_test.py
"""

import sys

PROMPT = (
    "Write a Python function called add that takes two integers a and b "
    "and returns their sum.\n\ndef add(a, b):\n"
)


def main():
    try:
        import ollama
    except ImportError:
        print("ollama package not installed. pip install ollama")
        sys.exit(1)

    model = "deepseek-coder:1.3b-base"
    try:
        resp = ollama.generate(model=model, prompt=PROMPT, options={"temperature": 0.0})
    except Exception as e:
        print("could not reach the model. is 'ollama pull deepseek-coder:1.3b-base' done")
        print("error:", e)
        sys.exit(1)

    text = resp.get("response", "")
    print("---- model output ----")
    print(text.strip())
    print("----------------------")

    # check for a function-shaped output
    if "return" in text:
        print("looks ok, smoke test passed")
    else:
        print("no return statement found, check the output above")


if __name__ == "__main__":
    main()
