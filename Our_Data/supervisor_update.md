# Project status update

To: Dr. Uchenna Ojiako
From: Gokul Selvaraj (24112493)
Date: 17 June 2026
Re: progress after the DPP feedback, end of Week 1 setup

Dear Dr. Ojiako,

Thank you for the feedback on the DPP. It was genuinely useful and I have used it to tighten the whole project rather than just patch the document. This is a short note on where I started, how I went about the research, what I have finalised, and the problems I hit on the way and how I dealt with them. I am not rewriting the DPP, as you said, I am carrying this into the IPR and FPR.

## How I started

I started from your comments and treated each one as a thing to fix. The aim was vague and was really a description, so I rewrote it as a single SMART statement that says what is being compared, on which model, on which benchmarks, with which metrics, and to what end. I cut the objectives down to five and made each measurable, and I added two that were missing, one for the comparative statistical analysis between the strategies, and one for validating the hallucination detection itself. I dropped the hypothesis and went with research questions, and I broke the one overloaded question into four smaller ones. I also pulled out the "Sailor 2.0" line from the analysis section, it did not fit and I should not have had it there.

The other thing I fixed early was the framing of the gap. The original proposal did not really say what previous authors had done or where they fell short, so I went back and built that properly from the reading.

## How I conducted the research

I read around the area before committing to anything, about eighteen sources, and I kept notes as I went rather than after, including the papers I decided not to use and why. A few decisions came directly out of that reading:

On the language choice, I had planned to use a "C subset" of a public benchmark. While checking the actual MultiPL-E benchmark I found it does not include plain C at all, the authors left C out on purpose because it has no natural list or dictionary type for their test harness. There is no free HumanEval style benchmark for plain C. So I moved the systems language to C++, which MultiPL-E does support (the humaneval-cpp set, 164 problems), keeps the memory safety angle that made C interesting, works with cppcheck, and gives me a clean parallel to the Python tasks with no extra benchmark building. I will update this wording in the IPR.

On compute, I was specific this time. The base model is DeepSeek-Coder-1.3B. For fine-tuning I named the actual training data (small open subsets of The Stack, with CodeAlpaca as a fallback), I set out the hallucination detection procedure and, importantly, how I will validate it by hand labelling a sample and reporting the false positive rate. I also wrote out the ethics, legal, professional and social points, the short version being that everything I use is permissively licensed and public, there are no human participants and no personal data.

I worked backwards from the results I want to be able to show, which made the methodology and the statistics plan fall out more naturally. For the statistics I am using Kruskal-Wallis with post-hoc tests for the rate and count metrics, McNemar or Cochran's Q for the paired pass@1 outcomes, and a two-way test for whether the language changes the result.

## What I have finalised

The full plan is written up as an Architecture document and a project repository (codeprobe). In short:

- Aim, four research questions, five objectives, all aligned to the feedback.
- Background and a clear gap statement with sources.
- A fixed, free, open stack that runs on my actual hardware (an 8GB laptop with no GPU) plus Google Colab free tier for the GPU work.
- A dated plan that fits the real module deadlines. The IPR (20 July) sits inside the working window as a hard milestone, the experimental work and a full FPR draft are done by early August, and the remaining time before the FPR and demonstration (both 1 September) is kept for your feedback and for improving the work.
- A Gantt chart with the tasks, subtasks, milestones and the three deadlines.

I have also finished the Week 1 setup: the literature notes, the repository skeleton, the environment and configuration, and the local model smoke test.

## Challenges and how I got past them

The C benchmark not existing was the biggest one, because the whole systems language half of the project depended on it. Rather than force it, I checked the source, accepted the constraint, and switched to C++, which actually strengthens the comparison and costs me nothing in feasibility.

The second was hardware. My laptop cannot run the 4-bit fine-tuning library properly because it has no GPU, and I only found this out by reading the library's own requirements rather than assuming. I split the work, the model runs locally as a quantised GGUF build for development and the lighter runs, and the fine-tuning and heavier generation go to Colab free with checkpointing so a dropped session does not cost me much.

The third was scope and time. Fifty days of real work is not a lot, so I deliberately kept the model small, fixed the benchmarks in advance, and built one pipeline that all three strategies share, so the only thing that changes between conditions is the strategy. I also left a clear buffer before submission for revisions instead of planning to finish on the deadline.

I would welcome a short check-in on the C to C++ change and on whether the four research questions look right to you before I move into the heavier build in Weeks 2 to 4. I will keep this updated each week.

Kind regards,
Gokul Selvaraj
