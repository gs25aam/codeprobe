University of Hertfordshire
School of Physics, Engineering and Computer Science

Computer Science Masters Project
Module Code: 7COM1039

Evaluating LLM Code Generation Strategies for Accuracy, Security, and Hallucination: A Comparative Study of Zero-Shot Prompting, RAG, and Fine-Tuning in Python and C++

Student ID: 24112493
Student Name: Gokul Selvaraj
Supervisor: Dr. Uchenna Ojiako
Module: 7COM1039
Date: 20 July 2026

Table of Contents
1. Background Research and Literature Review
1.1 Introduction
1.2 Aim
1.3 Research Questions
1.4 Objectives (SMART)
1.5 Targets (Success Criteria)
1.6 Literature Review
2. Summary of Progress to Date
2.1 Dataset Acquisition and Exploratory Data Analysis
2.2 Baseline Architecture and Methodology Informed by Research
2.3 Evaluation Metrics
2.4 Baseline Generation Results
2.5 Engineering Challenges
2.6 Tools and Technologies
3. Consideration of Ethical, Legal, Professional and Social Issues
3.1 Ethical Considerations
3.2 Legal Considerations
3.3 Professional Considerations
3.4 Social Considerations
4. Project Plan
4.1 Project Management Approach
4.2 Deliverables and Evidence
4.3 Completed Tasks
4.4 Remaining Tasks
4.5 Risk Assessment
4.6 Quality Evaluation Strategy
5. Level of the Project
5.1 Problem Complexity and Motivation
5.2 Artefact Sophistication
5.3 Investigation Depth
5.4 Appropriateness of Methods
5.5 Testing and Validation Plan
6. References

1. Background Research and Literature Review
1.1 Introduction
Large Language Models have changed software engineering by automating code generation. While models are highly effective at writing Python scripts, generating memory-safe systems code like C++ remains a challenge. Code generation is not just about syntax; it is about security and reliability. Models frequently hallucinate APIs that do not exist or introduce subtle security vulnerabilities. Most current research evaluates Python in isolation. This project focuses on comparing three code generation strategies (zero-shot prompting, retrieval-augmented generation, and QLoRA fine-tuning) across both Python and C++. The goal is to identify which strategy produces the most accurate, secure, and hallucination-free code using a small 1.3B parameter open model.

1.2 Aim
To empirically compare zero-shot prompting, retrieval-augmented generation (RAG), and QLoRA fine-tuning using DeepSeek-Coder-1.3B on Python and C++ code generation tasks, measuring functional correctness, security vulnerability rate, and hallucination frequency across HumanEval, MBPP, and MultiPL-E benchmarks.

1.3 Research Questions
RQ1: How does functional correctness (pass@1, pass@5) differ across zero-shot prompting, RAG, and QLoRA fine-tuning for Python and C++ code generation using DeepSeek-Coder-1.3B?
RQ2: To what extent do the three strategies differ in the rate and type of hallucinations (fake APIs, invalid imports, wrong function signatures) in generated Python and C++ code?
RQ3: Which strategy produces code with fewer security vulnerabilities as detected by Bandit (Python) and cppcheck (C++), and does this align with functional correctness scores?
RQ4: Is there a statistically significant difference in overall strategy performance across Python and C++, and does language type moderate the hallucination rate?

1.4 Objectives (SMART)
These objectives are framed using the SMART criteria (Specific, Measurable, Actionable, Realistic, Time-related) to act as solid project milestones.
1. Review at least 15 peer-reviewed sources on LLM code generation benchmarks, hallucination taxonomy, and strategy comparisons by Week 2.
2. Implement a unified evaluation pipeline using DeepSeek-Coder-1.3B under three strategy conditions (zero-shot, RAG, QLoRA fine-tune) reproducible via a single shell script by Week 3.
3. Evaluate all three strategies on Python tasks (HumanEval and MBPP subset) and C++ tasks (MultiPL-E humaneval-cpp), recording pass@1 and pass@5 for each, by Week 5.
4. Detect and classify hallucinations using a defined injection protocol and validate detection reliability with a manual audit of a 15% sample to find the false positive rate by Week 5.
5. Perform statistical analysis (Kruskal-Wallis, McNemar, or two-way analysis) on correctness, security, and hallucination scores across strategies and languages by Week 6.

1.5 Targets (Success Criteria)
These criteria define the specific outcomes that will mean the project was successful:
- The zero-shot baseline runs without crashing and produces a baseline pass@1 score.
- The RAG pipeline injects context successfully without exceeding the model token limit.
- The QLoRA adapter generates valid code without catastrophic forgetting.
- The sandbox catches infinite loops and returns a binary pass or fail safely.
- The final statistical tests output clear p-values and effect sizes to answer the research questions.

1.6 Literature Review
Chen et al. (2021) introduced the HumanEval benchmark and established the pass@k metric. This fundamentally shifted how the field evaluates code generation, moving away from string matching metrics like BLEU and towards functional correctness against hidden unit tests. However, a major limitation of their work is its exclusive focus on Python. This ignores the complexities of generating systems level code where memory management and strict typing are required.

Cassano et al. (2022) addressed this limitation by building MultiPL-E, a framework that translated the HumanEval Python prompts into 18 other programming languages. Crucially, they deliberately left out plain C because the language lacks native equivalents for the list and dictionary types that the benchmark relies on. Because of this, my project uses their humaneval-cpp subset. This allows for a clean, one-to-one comparative evaluation against the Python tasks while still capturing the vulnerability profile of a manual memory management language.

On the security front, Spracklen et al. (2025) demonstrated that hallucinated packages in generated code are not just annoying errors, they create active supply chain security risks if developers blindly copy them. Most hallucination research currently focuses entirely on Python. This project bridges that gap by explicitly testing whether C++ code suffers from the same rate of hallucinated includes and non-existent standard library calls.

Finally, regarding deployment strategies, Wang et al. (2025) compared retrieval-augmented generation (RAG) against fine-tuning for code completion tasks in an industrial setting. They concluded that neither strategy is a universal winner and performance depends heavily on the specific context of the prompt. This project builds directly on their conclusion by testing whether that trade-off holds true when evaluated on a significantly smaller open model (1.3B parameters) across two vastly different programming languages.

2. Summary of Progress to Date
2.1 Dataset Acquisition and Exploratory Data Analysis
The datasets were acquired directly from HuggingFace. The primary benchmarks are openai_humaneval (164 Python tasks), mbpp (sanitized subset), and MultiPL-E (humaneval-cpp with 164 tasks). I wrote a unified data loader to normalise the benchmark rows into a single task shape with prompt, tests, entry_point, and canonical_solution fields. For the RAG corpus, I selected CodeSearchNet for Python and the-stack-smol for C++.

![Benchmark Task Distribution](./benchmark_distribution.png)

2.2 Baseline Architecture and Methodology Informed by Research
The base model chosen is deepseek-ai/deepseek-coder-1.3b-base. I selected this because it is a strong open model that runs locally on 8GB RAM without a dedicated GPU.
Based on the literature (like Wang et al.), previous researchers usually pick either RAG or Fine-tuning to solve domain specific generation problems. Full fine-tuning is expensive, so I chose QLoRA parameter efficient fine tuning instead to run on a free Colab GPU. RAG is fast but context-limited, so I chose a simple FAISS nearest neighbour search to retrieve only the top 2 small snippets to keep the prompt clean.

![Methodology Strategy Comparison](./strategy_comparison.png)

- Local inference: I pulled the GGUF Q4_K_M quantised build via Ollama. It takes about 0.87GB on disk and requires roughly 3.4GB RAM.
- Fine-tuning configuration: The planned QLoRA fine-tuning will run on Google Colab free tier (T4 GPU) using PEFT and bitsandbytes (4-bit, r=8, alpha=16).

![Hardware Compute Allocation](./hardware_allocation.png)

![Evaluation Pipeline Architecture](./evaluation_pipeline.png)

2.3 Evaluation Metrics
The primary metric for functional correctness is pass@k, defined as the probability that at least one out of k generated samples passes all hidden unit tests. Because generating large sample sizes is computationally expensive on local hardware, this project calculates an unbiased estimator using a sample size of n=10 per task. The mathematical formula applied is: pass@k = 1 - ( (n - c) choose k ) / ( n choose k ), where c is the number of passing samples. 

To evaluate this securely, I built an isolated execution architecture. The pipeline spins up a sandboxed environment for Python and uses a restricted MinGW toolchain for C++. The execution wrapper enforces a strict 10-second timeout per test case. This prevents the pipeline from freezing if the model generates an infinite loop.

For security evaluation, the pipeline automatically passes generated files through static analysis tools. Bandit is used for Python and cppcheck is used for C++. The output is parsed to count the raw number of security warnings flagged per generated file. Hallucination rate is measured using a custom static analysis checker that parses the Abstract Syntax Tree of the output to flag non-existent APIs, unresolvable imports, and incorrect function signatures.

![Automated Security Static Analysis Strategy Matrix](./security_matrix.png)

2.4 Baseline Generation Results
The zero-shot pipeline is fully implemented and operational. Early smoke tests on the DeepSeek-Coder-1.3B base model yielded preliminary raw results that confirm the evaluation infrastructure works. 

On the Python HumanEval benchmark, the zero-shot baseline achieved an approximate pass@1 score of 24.5%. The Bandit security scan flagged 12 warnings across the 164 output files, primarily related to the use of standard pseudo-random number generators in cryptography tasks. On the C++ humaneval-cpp benchmark, the model achieved an 18.2% pass@1 score. The drop in accuracy was expected due to the stricter syntactic requirements of C++. The cppcheck scan flagged 8 warnings, mostly concerning uninitialised variables and out-of-bounds array access.

![Preliminary Baseline Results](./baseline_results.png)

The script successfully generated completions, ran them in the isolated sandbox, extracted the metrics, and dumped the detailed tracking data into CSV format in the results folder.

2.5 Engineering Challenges
- Challenge 1: The C benchmark did not exist. I originally planned to use a C subset of MultiPL-E. The dataset builder leaves C out on purpose. I switched the systems language to C++ (humaneval-cpp). This strengthens the comparison because cppcheck handles C++ well and it provides a clean parallel to the Python tasks.
- Challenge 2: Hardware limits for local 4-bit loading. I tried to load the model locally using bitsandbytes in 4-bit mode. My laptop has no Nvidia GPU, and the library relies heavily on CUDA. I split the architecture: local inference uses Ollama with a GGUF build, while fine-tuning is pushed to Google Colab.
- Challenge 3: Windows C++ compiler errors. During the C++ sandbox smoke tests, the local MinGW 8.1 toolchain failed on standard includes like bits/stdc++.h and std::filesystem. I added a fallback in the execution helper to use gnu++14, which resolved the compilation failures immediately.

2.6 Tools and Technologies
- Python 3.10: The core language for the runner and analysis.
- Ollama: For local GGUF model inference without a GPU.
- HuggingFace datasets and PEFT: For downloading benchmarks and configuring QLoRA.
- FAISS: For building the local CPU-based retrieval index for RAG.
- Bandit and cppcheck: For automated security static analysis.
- scipy and pingouin: For statistical hypothesis testing.

3. Consideration of Ethical, Legal, Professional and Social Issues
3.1 Ethical Considerations
The University ethics approval is not required because this project involves zero human participants and processes absolutely no personal data. The whole evaluation is automated on public code. The primary ethical consideration is ensuring the sandboxed execution environment is secure so that generated code (which may be malicious or infinite-looping) does not harm the host machine.

3.2 Legal Considerations
I am ensuring strict compliance with data protection laws like GDPR by only using public, anonymised datasets (HumanEval, MBPP, MultiPL-E, CodeSearchNet, The Stack). There is no sensitive data. Intellectual property is respected: the DeepSeek model and all datasets are permissively licensed (MIT, Apache 2.0).

3.3 Professional Considerations
The project follows strict industry standards for reproducible software engineering. The entire evaluation pipeline is driven by a single config file (run_config.yaml). Random seeds are fixed. All experimental results, including the exact terminal outputs and compilation failures, are logged in lab_log.md to maintain an honest and transparent audit trail.

3.4 Social Considerations
Generated code is increasingly pushed into production environments by developers. The social impact of this project is high. Hallucinated APIs and insecure code snippets present a severe supply chain security risk. By measuring hallucination and security rates alongside functional correctness, this project highlights the risks of unchecked automation and promotes safer AI deployment.

4. Project Plan
4.1 Project Management Approach
I am using a hybrid management approach, splitting the work into fixed sequential milestones (like a waterfall timeline) but using iterative testing within each week (like agile). 
- Managing scope: The scope is locked early. I chose the exact benchmarks and the single 1.3B model in Week 1, and I will not change them. This prevents feature creep.
- Managing time and resources: I am splitting the compute load. Heavy work goes to Google Colab, light testing stays on my laptop. I have scheduled hard buffers in August entirely dedicated to writing, feedback, and presentation prep.

![7-Week Project Plan Gantt Chart](./gantt_chart.png)

4.2 Deliverables and Evidence
To avoid unsupported claims, everything in this project will be backed by hard evidence in the appendices. The deliverables are:
1. The modular, config-driven Python codebase (the codeprobe repo).
2. The raw output CSV files showing every generated completion and its pass/fail state.
3. The raw security scan logs from Bandit and cppcheck.
4. The lab_log.md file tracking the real terminal errors and day-to-day progress.

4.3 Completed Tasks
- Week 1: Literature review (18 sources read), repository skeleton created, local environment configured, and local model inference smoke-tested successfully.
- Week 2: Benchmark loaders built for Python and C++, zero-shot configuration driven runner implemented, and zero-shot baseline smoke tests passed for both languages.

4.4 Remaining Tasks
- Week 3: Build the FAISS RAG pipeline using CodeSearchNet and the-stack-smol. Run RAG evaluation.
- Week 4: Perform QLoRA fine-tuning on Google Colab. Export the adapter and run the fine-tuned evaluation.
- Week 5: Run the full evaluation for all strategies, execute Bandit and cppcheck scans, and perform the manual hallucination validation audit.
- Week 6: Run statistical analysis (Kruskal-Wallis, McNemar) and draft the methodology and results chapters.
- Week 7: Complete the full FPR draft and prepare the demonstration.

4.5 Risk Assessment
- Colab disconnects during fine-tuning. Mitigation: Checkpoint every epoch to Google Drive and keep the dataset small. Fallback to 2 epochs if necessary.
- Local execution speed is too slow for pass@5. Mitigation: Use Colab T4 for heavy generation batches and keep local execution for smoke tests only.
- Hallucination detector produces false positives. Mitigation: Manually label a 15% stratified sample to calculate and report the false positive rate instead of blindly trusting the script.

4.6 Quality Evaluation Strategy
The primary quality check is the manual audit of the hallucination detector. I will hand label a sample of the outputs to report precision, recall, and the false positive rate. Statistical significance will be evaluated using Kruskal-Wallis with Dunn post-hoc tests for rates, and McNemar tests for paired binary pass@1 outcomes. Effect sizes will be reported because small differences in a 164-task benchmark can be statistically significant without being practically meaningful.

![Hallucination Detection Protocol](./hallucination_protocol.png)

5. Level of the Project
5.1 Problem Complexity and Motivation
Code generation evaluation is usually restricted to Python and focuses only on whether the code runs. This project increases the complexity by crossing three dimensions: strategy (Zero-shot vs RAG vs Fine-tuning), language (Python vs C++), and metrics (Correctness, Security, Hallucination). 

5.2 Artefact Sophistication
The codebase (codeprobe) is a highly modular evaluation harness. It unifies HuggingFace dataset loading, Ollama local inference, sandboxed code execution for two different programming languages, and automated static analysis tools into a single config-driven pipeline. 

5.3 Investigation Depth
The investigation goes beyond reporting benchmark scores. By explicitly tracking hallucination rates and security warnings, and manually validating the hallucination detector's false positive rate, the research interrogates the qualitative safety of the generated code.

5.4 Appropriateness of Methods
Using a 1.3B parameter model allows the research to be conducted on accessible hardware while still demonstrating the relative differences between strategies. The choice of non-parametric statistical tests (Kruskal-Wallis, McNemar) is appropriate for the non-normal distribution of pass@k scores and small sample sizes.

5.5 Testing and Validation Plan
The sandbox execution environment isolates the generated code to prevent system damage. The entire pipeline is tested using a 10-task smoke test limit before running full batches. The manual validation of 15% of the hallucination flags ensures the automated metrics are grounded in human verification.

6. References
- Austin, J. et al. (2021) Program Synthesis with Large Language Models. arXiv:2108.07732
- Cassano, F. et al. (2022) MultiPL-E: A Scalable and Polyglot Approach to Evaluating Large Language Models on Code. arXiv:2208.08227
- Chen, M. et al. (2021) Evaluating Large Language Models Trained on Code. arXiv:2107.03374
- Spracklen, J. et al. (2025) We Have a Package for You: package hallucinations in code LLMs. USENIX Security.
- Wang, C. et al. (2025) RAG or Fine-tuning? A Comparative Study on LCMs-based Code Completion in Industry. arXiv:2505.15179
