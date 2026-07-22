# Architecture and project plan

Project: Evaluating LLM Code Generation Strategies for Accuracy, Security, and Hallucination. A comparative study of zero-shot prompting, retrieval-augmented generation, and fine-tuning in Python and C++.

Student: Gokul Selvaraj (24112493)
Supervisor: Dr. Uchenna Ojiako
Module: 7COM1039 Advanced Computer Science Masters Project
Last updated: 17 June 2026

## How this document is written (please keep to it)

This is my own working blueprint. It feeds my IPR and FPR, it is not a rewrite of the DPP. I am keeping it in plain first person because it is meant to track what I actually decide and do, not to sound like a brochure.

One rule I am holding myself to across every document in this project (this file, the lab log, the IPR, the FPR, the README, even commit messages): it has to read like I wrote it by hand. No em dashes. British spelling. No AI filler words such as delve, leverage, harness, robust (unless I literally mean robust code), tapestry, realm, comprehensive, intricate, and so on. Sentences should vary in length. Some short. Some longer where I am working through a point. I will also write down the things that only I could know, the actual errors and the runs that broke, because that is the part no tool can fake and it is also just good lab practice.

## What changed from my first draft, and why

When I first scoped this I had a few things wrong, and I want them recorded so I do not repeat them.

First, the C benchmark. My early notes said I would use a "MultiPL-E C subset" of 164 problems. That was a mistake. MultiPL-E does not ship plain C. Its language list is fixed in the dataset builder as cpp, cs, d, go, java, jl, js, lua, php, pl, py, r, rb, rkt, rs, scala, sh, swift, ts, and the MultiPL-E paper says directly that they left out C and SQL because those languages do not have natural analogues for the list and dictionary types the benchmark relies on. So there is no free, public, HumanEval parallel benchmark for plain C. After thinking about it I moved the systems language to C++ using MultiPL-E humaneval-cpp (164 problems). C++ still gives me the manual memory management and the higher vulnerability profile that made C interesting, cppcheck handles C++ fine, and I get a clean parallel to the Python HumanEval set with no extra benchmark building. I will reflect this wording change in the IPR.

Second, the model on my laptop. I assumed I could load the model in 4-bit with bitsandbytes locally. My laptop is 8GB RAM with no dedicated GPU, and bitsandbytes 4-bit really wants CUDA. Its CPU path exists now but it is fiddly and not something I want my whole project sitting on. The reliable free route on this machine is GGUF (the Q4_K_M build of deepseek-coder-1.3b is about 0.87GB and needs roughly 3.4GB RAM) run through Ollama or llama.cpp. So local is for development, smoke tests, the RAG index, security scans, stats and writing. The GPU work, meaning QLoRA fine-tuning and the heavier generation batches, goes to Google Colab free tier on a T4, with checkpoints and results saved to Drive.

Third, the "Sailor 2.0" line that was in the DPP analysis section. It does not belong here and I have dropped it.

## Aim

To compare three code generation strategies, zero-shot prompting, retrieval-augmented generation (RAG) and QLoRA fine-tuning, using one fixed open model (DeepSeek-Coder-1.3B) on Python (HumanEval and an MBPP subset) and C++ (MultiPL-E humaneval-cpp) tasks, measuring functional correctness (pass@1 and pass@5), security warning rate (Bandit for Python, cppcheck for C++) and hallucination rate, and to work out with statistical testing which strategy is most effective per language, within the project window.

That is meant to be one SMART statement. It is specific (named model, named benchmarks, named metrics), measurable (pass@k, warning counts, hallucination rate), achievable on free compute, relevant to the gap below, and time bound to the project.

## Research questions

I am using research questions, not a hypothesis, and I have split the old single loaded question into four.

RQ1. How does functional correctness (pass@1, pass@5) differ across zero-shot, RAG and QLoRA fine-tuning for Python and C++ on DeepSeek-Coder-1.3B?

RQ2. How do the three strategies differ in the rate and type of hallucination (non-existent APIs or packages, invalid imports or includes, wrong function signatures) across Python and C++?

RQ3. Which strategy produces fewer security warnings (Bandit, cppcheck), and does that line up with the correctness results or not?

RQ4. Are the differences between strategies statistically significant, and does the language (Python versus C++) change the picture, that is, is there an interaction?

## Objectives (SMART)

These are the subgoals I need to tick off. I have framed them using the SMART criteria (Specific, Measurable, Actionable, Realistic, Time-related) so they act as solid milestones for the plan.

O1. Review at least 15 peer reviewed or arXiv sources on code generation benchmarks, hallucination, and strategy comparison, and write a short gap statement from them, by the end of the setup phase.

O2. Build one evaluation pipeline, driven by a single config, that runs all three strategies on both languages under identical prompt and decoding settings, by the end of the retrieval stage.

O3. Evaluate all three strategies on at least 160 Python tasks (HumanEval 164 plus an MBPP subset) and the 164 C++ tasks, recording pass@1, pass@5 and security warning counts, by the end of the evaluation stage.

O4. Implement the hallucination detection procedure and validate it against a manually labelled sample, reporting its precision, recall and false positive rate, by the end of the evaluation stage.

O5. Run the statistical analysis (Kruskal-Wallis with Dunn post-hoc across strategies, McNemar or Cochran's Q on the paired pass@1 outcomes, and a two-way strategy by language analysis for RQ4) with effect sizes, by the end of the analysis stage.

## Targets (Success Criteria)

These are the specific criteria that will tell me if the plan actually worked.
- The zero-shot baseline runs without crashing and produces a baseline pass@1 score.
- The RAG pipeline successfully injects relevant context without blowing past the model context window limit.
- The QLoRA adapter loads and generates valid Python/C++ code without catastrophic forgetting.
- The sandbox executes generated code safely, catching infinite loops with a timeout, and returns a binary pass or fail.
- The hallucination parser correctly flags fake APIs in the injected test cases.
- The final statistical tests run and output a clear p-value and effect size, allowing me to answer the research questions definitively.

## Background and the gap I am filling

The short version of the reading is this. HumanEval (Chen et al., 2021) and MBPP (Austin et al., 2021) set the standard way of measuring whether generated code actually runs, using pass@k against hidden tests. They are both Python only, which is the limitation everyone inherits. MultiPL-E (Cassano et al., 2022) translated those benchmarks into many languages and made cross-language comparison possible, although as noted it skips C. On the hallucination side the field has started to organise itself, with a taxonomy and benchmark work appearing in 2024 and 2025, and Spracklen et al. (2025) showed that hallucinated package names are a real supply chain risk, not just an annoyance. On the strategy side, Wang et al. (2025) compared RAG and fine-tuning for code completion in an industrial setting and found it is not a clean win for either, it depends on the task.

What I could not find is a single study that takes one small open model, under 2B parameters, and compares all three strategies on both a scripting language and a systems language with correctness, security and hallucination measured together. Most hallucination work is Python only and on standalone functions. And almost nobody reports whether their hallucination detector is actually reliable, that is, what its false positive rate is. Those three things are the gap, and they are what O3, O4 and O5 are pointed at. I will expand all of this properly in Chapter 2 with the sources argued one by one rather than dumped.

## Scope

In scope: one model (DeepSeek-Coder-1.3B base), three strategies, two languages, three metric families (correctness, security, hallucination), and the statistics to compare them. Out of scope: training a new model, larger models, repository level tasks like SWE-bench (its issue resolution format does not map onto function level generation, so I considered it and left it out), and anything that needs paid compute.

## Model and stack (all free and open)

| Part             | Choice                                                                                                       | Why                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| Base model       | deepseek-ai/deepseek-coder-1.3b-base                                                                         | open, strong for its size, and runs locally as GGUF          |
| Local inference  | GGUF Q4_K_M via Ollama or llama.cpp                                                                          | works on 8GB, no GPU needed                                  |
| Fine-tuning      | QLoRA (PEFT plus bitsandbytes, 4-bit, r=8, alpha=16) on Colab free T4                                        | the only free way to fine-tune this without local GPU        |
| Fine-tune data   | bigcode/the-stack-smol Python and C++ subsets (~15k functions), completion style; CodeAlpaca-20k as fallback | matches the completion format of HumanEval, fully open       |
| RAG retrieval    | FAISS on CPU. Python corpus CodeSearchNet, C++ corpus the-stack-smol C++ subset                              | CodeSearchNet has no C++, so I split the corpus per language |
| Python benchmark | HumanEval plus MBPP subset                                                                                   | standard, public                                             |
| C++ benchmark    | MultiPL-E humaneval-cpp (164)                                                                                | public, parallel to HumanEval                                |
| Security         | Bandit (Python), cppcheck (C++)                                                                              | free, scriptable                                             |
| Statistics       | scipy and pingouin                                                                                           | free                                                         |
| Writing          | Word or Overleaf                                                                                             | provided by the university                                   |

## Methodology Informed by Research

Based on the literature (like Wang et al.), previous researchers usually pick either RAG or Fine-tuning to solve domain specific generation problems. 
- Full fine-tuning gives the model permanent knowledge, but it is expensive and requires a huge GPU. I chose QLoRA parameter efficient fine tuning instead. It is much cheaper and runs on a free Colab GPU, but the disadvantage is that it might not learn complex new C++ syntax as deeply as a full fine-tune.
- RAG is cheap and fast because it just pastes context into the prompt. The disadvantage is that the context window is limited, and feeding a 1.3B model too much context makes it confused. I chose a simple FAISS nearest neighbour search to retrieve only the top 2 small snippets to keep the prompt clean.
- I chose to compare these three strategies (Zero-shot, RAG, QLoRA) side by side under identical conditions to see exactly where the trade offs sit for small open models, which is the exact gap in current literature.

## Ethics, legal, professional, social

Ethical: The University ethics approval is not required because this project involves zero human participants and processes absolutely no personal data. The whole evaluation is automated on public code. The main ethical duty is avoiding harm to the host machine, which I manage by running all generated code in an isolated sandbox with strict timeouts.

Legal: I am ensuring compliance with data protection laws like GDPR by only using public, anonymised datasets (HumanEval, MBPP, MultiPL-E, CodeSearchNet, The Stack). There is no sensitive data. Intellectually property is respected: the model and all datasets are permissively licensed (MIT, Apache 2.0).

Professional: The project follows strict industry standards for reproducible software engineering. The whole pipeline is controlled by a single YAML config file. Random seeds are fixed. All outputs and errors are dumped to a running lab log to maintain accountability.

Social: Generated code is increasingly pushed into production environments by developers. The social impact of this project is high. Hallucinated APIs and insecure code snippets present a severe supply chain security risk. By measuring these flaws, this research promotes safer deployment of AI tools and highlights the risks of unchecked automation.

## Project Management Approach

I am using a hybrid management approach, splitting the work into fixed sequential milestones (like a waterfall timeline) but using iterative testing within each week (like agile). 
- Managing scope: The scope is locked early. I chose the exact benchmarks and the single 1.3B model in Week 1, and I will not change them. This prevents feature creep.
- Managing time and resources: I am splitting the compute load. Heavy work goes to Google Colab, light testing stays on my laptop. I have scheduled hard buffers in August entirely dedicated to writing, feedback, and presentation prep.
- Managing quality: The primary quality strategy is the manual audit. I will not just trust the automated hallucination script; I will hand label a 15% stratified sample to find the precision, recall, and false positive rate. Statistical significance will be tested formally (Kruskal-Wallis, McNemar) to ensure conclusions are mathematically sound.

## Deliverables and Evidence

To avoid unsupported claims, everything in this project will be backed by hard evidence in the appendices. The deliverables are:
1. The modular, config driven Python codebase (the `codeprobe` repo).
2. The raw output CSV files showing every generated completion and its pass/fail state.
3. The raw security scan logs from Bandit and cppcheck.
4. The `lab_log.md` file tracking the real terminal errors and day-to-day progress.

## Deadlines (from the module)

- IPR due Sunday 20 July, 16:00. This sits inside the working window, so it is a hard milestone, not an afterthought.
- FPR due Monday 1 September, 16:00.
- Demonstration due Monday 1 September, 23:59.

The plan is 50 working days of execution (18 June to 6 August) that produce a full FPR draft, then a 26 day buffer (7 August to 1 September) for supervisor feedback, fixes, polish and demo prep. The IPR gets written and submitted from the work already done by then.

## Execution plan (50 day run)

Setup phase (18 to 24 June). Literature review and setup. Read 15 plus papers, build the repo skeleton, install the environment (Python 3.10, transformers, FAISS, Bandit, cppcheck, Ollama with the GGUF model), and get a local inference smoke test working. Milestone M1: lit notes plus a model that answers a hello-world prompt locally.

Benchmark runner phase (25 June to 1 July). Benchmarks and zero-shot. Load HumanEval, MBPP and humaneval-cpp, build the config driven runner with the pass@k scorer and a sandboxed executor, run a 10 task smoke then the full zero-shot baseline. Milestone M2: zero-shot results for both languages.

Retrieval phase (2 to 8 July). RAG. Build the FAISS index (CodeSearchNet for Python, the-stack-smol C++ for C++), the retrieval prompt builder, and run RAG on both languages. Milestone M3: RAG versus zero-shot comparison.

Fine-tuning phase (9 to 15 July). Fine-tuning, the riskiest phase. QLoRA on Colab over the small Python and C++ corpus, checkpoint every epoch to Drive, export, run on both languages. Fallback if Colab is flaky: drop to 2 epochs and still get a valid comparison. Milestone M4: fine-tuned adapter plus first comparison.

Evaluation phase (16 to 22 July). IPR and full evaluation. Write and submit the IPR by 20 July from the earlier work, and in parallel run all three strategies across both languages on the full benchmark, run Bandit and cppcheck on every output, run the hallucination protocol and the manual validation sample. Milestone M5a: IPR submitted (20 July). Milestone M5b: full results saved to CSV.

Analysis phase (23 to 29 July). Analysis and writing. Run the statistics, build the tables and figures, draft the Methodology and Results chapters. Milestone M6: stats done, Ch3 and Ch4 drafted.

Writing phase (30 July to 6 August). FPR draft. Write the Introduction, Literature Review, Discussion and Conclusion, drop in the Gantt figure, write the reproducibility README, fix citations. Milestone M7: full FPR draft ready for the supervisor.

## Feedback and improvement buffer (7 August to 1 September)

7 to 17 August: send the draft to Dr. Ojiako, work through the feedback, rerun or extend experiments if the results need shoring up.

18 to 28 August: finalise the FPR, tighten figures and citations, read it out loud and fix anything that sounds like a press release.

29 August to 1 September: prepare the demonstration (script, slides, a recorded or live run), submit the FPR (1 September, 16:00) and do the demonstration (1 September, 23:59).

## Gantt chart

Weeks run Wednesday to the next, starting 18 June. W8 to W11 cover the buffer.

| Task                     | W1  | W2  | W3  | W4  | W5  | W6  | W7  | W8  | W9  | W10 | W11 |
| ------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Literature review        | XX  | x   |     |     |     |     | x   |     |     |     |     |
| Environment setup        | XX  |     |     |     |     |     |     |     |     |     |     |
| Benchmarks + runner      |     | XX  |     |     |     |     |     |     |     |     |     |
| Zero-shot baseline       |     | XX  |     |     |     |     |     |     |     |     |     |
| RAG pipeline             |     |     | XX  |     |     |     |     |     |     |     |     |
| Fine-tuning (Colab)      |     |     |     | XX  |     |     |     |     |     |     |     |
| IPR write + submit       |     |     |     |     | XX  |     |     |     |     |     |     |
| Full eval run            |     |     |     |     | XX  |     |     |     |     |     |     |
| Security + hallucination |     |     |     |     | XX  |     |     |     |     |     |     |
| Statistics               |     |     |     |     |     | XX  |     |     |     |     |     |
| Write Ch3 + Ch4          |     |     |     |     |     | XX  |     |     |     |     |     |
| Write Ch1, Ch2, Ch5, Ch6 |     |     |     |     |     |     | XX  |     |     |     |     |
| Supervisor feedback      |     |     |     |     |     |     |     | XX  | XX  |     |     |
| Finalise FPR             |     |     |     |     |     |     |     |     | x   | XX  |     |
| Demo prep + submit       |     |     |     |     |     |     |     |     |     |     | XX  |

Milestones: M1 end of setup phase, M2 end of benchmark runner phase, M3 end of retrieval phase, M4 end of fine-tuning phase, M5a 20 July (IPR), M5b end of evaluation phase, M6 end of analysis phase, M7 end of writing phase. Module deadlines: IPR 20 July, FPR 1 September, Demonstration 1 September.

## Repository layout

```
codeprobe/
  README.md
  requirements.txt
  lab_log.md          (tracked, this is the evidence I show the supervisor)
  docs/
    lit_review_notes.md
  config/
    run_config.yaml
  benchmarks/
    (humaneval, mbpp, humaneval-cpp loaded here)
  pipelines/
    zero_shot.py
    rag_pipeline.py
    finetune/        (Colab notebook + QLoRA config)
    smoke_test.py
  evaluation/
    eval_runner.py
    sandbox.py
    bandit_runner.py
    cppcheck_runner.py
    hallucination_probe.py
  results/
    raw_results.csv
  analysis/
    stats_analysis.py
```

## Risk register

- Colab free disconnects during fine-tuning. Likely. Mitigation: checkpoint every epoch to Drive, small save_steps, fallback to 2 epochs.
- CPU generation too slow for pass@5 locally. Mitigation: do the heavy batches on Colab T4, keep local for smoke tests.
- 1.3B model scores low, especially on C++. Possible, and actually fine, the study is about comparing strategies, not about hitting a high absolute score. I will report it honestly.
- Hallucination detector is noisy. That is exactly why O4 measures its false positive rate rather than trusting it.
- Scope creep. Mitigation: the scope section above, and the fixed benchmark choice.

## Key references

Chen, M. et al. (2021) Evaluating Large Language Models Trained on Code. arXiv:2107.03374
Austin, J. et al. (2021) Program Synthesis with Large Language Models. arXiv:2108.07732
Cassano, F. et al. (2022) MultiPL-E. arXiv:2208.08227
Husain, H. et al. (2019) CodeSearchNet Challenge. arXiv:1909.09436
Lewis, P. et al. (2020) Retrieval-Augmented Generation for Knowledge-Intensive NLP. arXiv:2005.11401
Hu, E. et al. (2021) LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685
Dettmers, T. et al. (2023) QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314
Guo, D. et al. (2024) DeepSeek-Coder. arXiv:2401.14196
Wang, C. et al. (2025) RAG or Fine-tuning? A Comparative Study on LCMs-based Code Completion in Industry. arXiv:2505.15179
Spracklen, J. et al. (2025) We Have a Package for You: package hallucinations in code LLMs. USENIX Security.
