# Literature notes

These are my reading notes, not the chapter. I am writing them as I go so I remember what I actually thought about each paper, including the ones I ended up not using. The gap statement at the bottom comes out of these notes. I will tidy the citations and turn this into Chapter 2 prose later, so right now it is a bit rough.

Target was 15 sources. I have 18 here, which is enough to write the gap and still have a couple in reserve.

## Benchmarks (the correctness side)

1. Chen et al. (2021), HumanEval, arXiv:2107.03374. The paper that introduced pass@k and the 164 hand written problems. The idea I am taking is functional correctness measured by running hidden unit tests, not by string matching. The obvious limit, and the one everyone inherits, is that it is Python only and the problems are short standalone functions. Good starting point, not the whole story.

2. Austin et al. (2021), MBPP, arXiv:2108.07732. Roughly 1000 short Python problems, crowd sourced. I am only using a subset (about 150) because running pass@5 over all of them on free compute is not worth it. MBPP is easier and more "everyday" than HumanEval, so having both gives a slightly broader picture of Python correctness.

3. Liu et al. (2023), EvalPlus, arXiv:2305.01210. This one is a useful warning. They show HumanEval's tests are thin, and that lots of "correct" solutions fail once you add more tests. So pass@1 on plain HumanEval probably overstates things. I might use the extra tests if time allows, but at minimum I should mention in the discussion that my numbers sit on top of a benchmark that is known to be a bit lenient.

4. Cassano et al. (2022), MultiPL-E, arXiv:2208.08227. This is what lets me go multi language. They translate HumanEval and MBPP into many languages using small compilers. Important detail I got wrong at first: they explicitly do not include plain C (no natural list/dict analogue), so C++ via `humaneval-cpp` is the systems language I can actually use here. The translation is mechanical, so the C++ problems are the same problems as Python HumanEval, which is good for a fair comparison and means no extra benchmark building.

5. Peng et al. (2024), HumanEval-XL, arXiv:2402.16694. Another multilingual extension, more about cross lingual natural language prompts. I read it mainly to confirm it would not give me C either (it does not), which is part of why I settled on MultiPL-E for C++.

6. Jimenez et al. (2024), SWE-bench, arXiv:2310.06770. Considered and dropped. It is real GitHub issue resolution at repo scale, which is closer to "real" software but completely different from function level generation, and way too heavy for a 1.3B model on free compute. I am noting it so the methodology shows I thought about repo level tasks and chose not to. Wrong tool for this question.

## The model and the strategies

7. Guo et al. (2024), DeepSeek-Coder, arXiv:2401.14196. The model family I am using. The 1.3B base is small enough to run as GGUF on my laptop and to fine-tune with QLoRA on Colab. I am using the base, not the instruct, because HumanEval/MultiPL-E are completion style (continue the function from its signature), which base models handle fine.

8. Lewis et al. (2020), RAG, arXiv:2005.11401. The original retrieval augmented generation paper, from the NLP/QA world, not code. I am citing it as the source of the idea and then being honest that applying it to code retrieval is not the same thing, the retrieval unit and the notion of a "relevant" snippet are different. This is one of my older sources and it is useful to show how the idea moved from QA into code.

9. Hu et al. (2021), LoRA, arXiv:2106.09685. Low rank adapters. Background for the fine-tuning condition.

10. Dettmers et al. (2023), QLoRA, arXiv:2305.14314. 4-bit base plus LoRA adapters, which is the only realistic way I can fine-tune a 1.3B model on a free T4. This is also where my local bitsandbytes assumption came from, and where I learned the hard way that the 4-bit path really wants CUDA, so it stays on Colab.

11. Wang et al. (2025), RAG or Fine-tuning for code completion in industry, arXiv:2505.15179. The closest paper to my question. They compare RAG and fine-tuning for completion and the takeaway is that it depends, neither wins outright. Two things I would push back on for my own framing: it is industrial completion not benchmark function generation, and it does not bring hallucination or security into the comparison. That space, all three strategies plus those two extra metrics, is where I am sitting.

## Corpora for RAG and fine-tuning

12. Husain et al. (2019), CodeSearchNet, arXiv:1909.09436. The retrieval corpus for the Python side. Decent docstring/code pairs. The catch I have to design around: its languages are go, java, javascript, php, python, ruby. No C++. So I cannot use it for the C++ RAG corpus, which is annoying and pushed me to The Stack for C++.

13. Kocetkov et al. (2022), The Stack, arXiv:2211.15533. Permissively licensed source in many languages including C++. I am using the small subset (the-stack-smol) for the C++ RAG corpus and for the fine-tuning mix. Licensing is clean, which matters for the legal part of ELPS.

## Hallucination and security (the part that makes this more than a replication)

14. Spracklen et al. (2025), package hallucinations, USENIX Security. Shows models invent package names that do not exist, and that attackers can register those names (slopsquatting). This is the strongest "why does hallucination matter" source I have, it turns hallucination from a quality nuisance into a security problem. Could not pin a stable arXiv id for it, will fix the reference later.

15. arXiv:2409.20550, hallucination in practical code generation. Useful because it points out prior hallucination work is mostly standalone function level and leaves non-Python contexts open. That sentence is basically half my gap.

16. arXiv:2504.20799, taxonomy / benchmark / mitigation for code hallucination. Gives me the categories I am using (fake APIs, wrong signatures, and so on). I will lean on its taxonomy for how I label hallucinations, while noting that none of these papers report how reliable their own detector is.

17. Pearce et al. (2022), Asleep at the Keyboard, IEEE S&P. Older, Copilot era, found a large fraction of generated code had security weaknesses. Good for motivating the security metric and for showing the problem predates the current models. Tooling is different from mine (they used CodeQL scenarios, I am using Bandit and cppcheck), so I will not over claim comparability.

18. Tooling: Bandit (PyCQA) for Python and cppcheck for C++. Not papers, but I am noting them because the security results depend entirely on what these tools flag, and both produce false positives. cppcheck in particular needs the right `--std` or it complains about valid modern C++, which I need to handle in the runner.

## Gap statement (draft, comes from the above)

Correctness benchmarking is solved well enough and is mostly Python (1 to 5). Hallucination is being mapped out but stays Python and standalone, and nobody really checks whether their detector is trustworthy (14 to 16). Security of generated code is a known problem (17) but is rarely measured in the same study as correctness and hallucination, and almost never across strategies. Strategy comparisons exist (11) but not with hallucination and security folded in, and not on a small open model across both a scripting and a systems language.

So the gap I am taking: one fixed small open model (DeepSeek-Coder-1.3B), three strategies (zero-shot, RAG, QLoRA), two languages (Python and C++), three metric families measured together (correctness, security, hallucination), plus a statistical comparison and an honest report of how reliable the hallucination detector actually is. The last point, reporting the detector's false positive rate, is small but I have not seen it done and it directly answers the supervisor's point about validating the detection procedure.
