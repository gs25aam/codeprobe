# Setup checklist (run on the work machine)

I am doing this on a different machine, so this is the order I follow after unzipping the folder. Do not copy the `.venv` across, make a fresh one here.

1. Python 3.10. Check with `python --version`. If it is older, install 3.10+.

2. Virtual environment and deps:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Ollama. Install from https://ollama.com, then pull the model:

   ```
   ollama pull deepseek-coder:1.3b-base
   ```

   First pull downloads about 1GB. The Ollama service needs to be running (it starts on install).

4. C++ toolchain. Two things, both for the C++ weeks but worth getting now:
   - cppcheck (static security analysis) from https://cppcheck.sourceforge.io, confirm `cppcheck --version`.
   - a C++ compiler to actually compile and run the generated code: MinGW-w64 (g++) on Windows, or `build-essential` on Linux. Confirm `g++ --version`.

5. Validate everything in one go:

   ```
   python verify_setup.py
   ```

   It prints a PASS/FAIL line per item and ends with "M1 complete" when local inference works.

6. Smoke test on its own (optional, the validator already does this):

   ```
   python pipelines/smoke_test.py
   ```

7. Paste the validator output into `lab_log.md`, fails included. Fill the placeholders under the setup entries with the real pip output, the ollama pull line, and the generation result.

## What "done" means for setup

- `docs/lit_review_notes.md` exists with 15+ sources and a gap statement. Done already.
- Repo skeleton in place. Done already.
- Environment installed and `verify_setup.py` prints "M1 complete".
- `lab_log.md` has the real terminal output pasted in.

When all four are true, the setup is complete and I can start the benchmark runner work.
