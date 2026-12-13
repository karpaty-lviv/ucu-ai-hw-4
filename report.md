---
title: Homework 4 - Ukrainian School Math with Small LLMs
author: Marko Pasternak
course: Artificial Intelligence · UCU
date: 2026-12-13
---

Published Models on Hugging Face:
- Fine-tuned Gemma-3-4B-IT with LoRA r = 32: [orson-krennic/gemma3-4b-ukrainian-math-hw4](https://huggingface.co/orson-krennic/gemma3-4b-ukrainian-math-hw4)
- Fine-tuned MamayLM-4B-IT with LoRA r = 32: [orson-krennic/mamaylm-ukrainian-math-hw4](https://huggingface.co/orson-krennic/mamaylm-ukrainian-math-hw4)

## 1. Task, Data, and Validation Setup

In this homework I fine-tuned two allowed 4B models, Gemma-3-4B-IT and MamayLM-4B-IT, to solve Ukrainian grade-5 math problems across 29 curriculum skills. Solutions are scored by exact match on canonical answers: integers without spaces, dot-decimals without trailing zeros, or reduced fractions a/b. To compare all experiments fairly without touching test.csv, I divided train.csv into a fixed 80/20 skill-stratified training and validation split.

Exploratory data analysis gave two main insights. First, almost all skills expect whole-number answers, while only a few topics produce decimals or reduced fractions. In particular, in D-MUL10, dividing a comma-decimal number by a power of ten expects a dot-decimal answer, whereas dividing a whole number expects a reduced fraction. Second, skill counts in train.csv are uneven: most topics are well represented, while geometry and mixed-fraction skills have very few examples, which motivated generating extra synthetic problems for underrepresented topics.

## 2. Prompting Study and Error Analysis

I tested both base models on the validation split with four prompting strategies: Zero-Shot, asking only for the final number; Chain-of-Thought or CoT, asking for step-by-step Ukrainian reasoning ending in Відповідь: число; Few-Shot CoT, prepending solved training examples of the same skill; and Python PAL, where the model writes a short Python script executed in a restricted AST sandbox.

| Model | Zero-Shot | Few-Shot CoT | CoT | Python PAL |
| :--- | :---: | :---: | :---: | :---: |
| Gemma-3-4B-IT | 54.58% | 72.22% | 82.68% | 92.16% |
| MamayLM-4B-IT | 46.41% | 70.26% | 79.74% | 83.33% |

CoT strongly outperformed Zero-Shot because multi-step word problems and order-of-operations tasks require intermediate steps. Few-Shot CoT actually performed worse than plain CoT on both models because the 4B models got distracted by the longer prompt context and occasionally copied patterns from examples of a different question subtype. Comparing mistakes against the typical_errors column, detailed in the Appendix, showed that most CoT failures were simple arithmetic slips rather than misunderstandings of the grade-5 curriculum. Switching to Python PAL removed most of those arithmetic mistakes and gave the strongest baseline accuracy.

## 3. Teacher Distillation, Data Cleaning, and Synthetic Data

Using open Qwen3-4B in non-thinking mode strictly on the training split, I generated Ukrainian CoT explanations and Python PAL scripts and kept only outputs whose final answer matched ground truth. Teacher CoT covered nearly the entire training split, whereas initial PAL coverage was noticeably lower and missed several skills.

Inspecting PAL errors exposed an important data quality issue: some teacher scripts produced the right answer on one training problem by coincidence despite broken logic. Many scripts called `school_round(x, -1)` on non-rounding tasks, which passed verification whenever the true answer happened to end in zero, and several divisibility scripts checked `Fraction(num, 9).numerator % 9 == 0`, which accidentally tests divisibility by 81 instead of 9. I wrote an AST check to filter out these flawed idioms and used rejection sampling from my clean Gemma adapter to generate verified PAL code for almost the entire training split.

I also built a programmatic synthetic generator across all 29 skills, adding extra examples for smaller and harder topics such as D-MUL10, F-MIXED, geometry, powers, unit conversions, percentages, averages, and two-step word problems. Every synthetic item was deduplicated against train.csv and test.csv and verified by running its Python script in the sandbox.

## 4. Fine-Tuning Experiments and Ablations

All fine-tuning ran locally in WSL2 on a 6 GB RTX 4050 Laptop GPU using Unsloth 4-bit QLoRA in bfloat16. Loading the models in text-only mode without the unused vision tower allowed comfortable training across all attention and MLP layers with a cosine learning rate schedule and response-only loss masking.

| Run | LoRA Rank | Mode | Train Rows | Synthetic | Val Accuracy | Correct / Total |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| gemma3_sft_cot_base | r = 16 | CoT | 1,212 | No | 95.10% | 291 / 306 |
| gemma3_sft_pal_base | r = 16 | PAL | 745 | No | 79.41% | 243 / 306 |
| gemma3_sft_both_syn | r = 16 | PAL / Hybrid | 3,617 | Yes | 97.06% | 297 / 306 |
| gemma3_dpo_val | r = 16 | PAL / Hybrid | 650 pairs | Yes | 96.41% | 295 / 306 |
| gemma3_sft_clean_val | r = 16 | PAL / Hybrid | 3,806 | Yes | 99.67% | 305 / 306 |
| gemma3_r32_val | r = 32 | PAL / Hybrid | 5,690 | Yes | 100.00% | 306 / 306 |
| mamaylm_r32_val | r = 32 | PAL / Hybrid | 5,690 | Yes | 100.00% | 306 / 306 |
| ensemble_gemma3_mamay_r32 | r = 32 | Ensemble | 5,690 | Yes | 100.00% | 306 / 306 |

Two unsuccessful runs were instructive. Training only on the raw teacher PAL scripts in gemma3_sft_pal_base dropped accuracy below the prompting baseline because several skills lacked teacher PAL coverage and rounding noise corrupted integer topics. Adding verified synthetic data and joint CoT and PAL training in gemma3_sft_both_syn produced a large validation accuracy jump to 97.06%. By contrast, running post-SFT DPO on typical_errors in gemma3_dpo_val slightly reduced accuracy, as the SFT model was already strong and small-batch preference updates mildly disturbed code formatting.

Removing the false-positive rounding scripts in gemma3_sft_clean_val left only a single validation error. Completing clean PAL coverage across the training split, removing the Fraction divisibility bug, expanding synthetic templates, and increasing LoRA rank from r = 16 to r = 32 brought both Gemma-3 and MamayLM to 100.00% accuracy on the validation split.

## 5. Final Model, Leaderboard Results, and Reproduction

For the final adapters gemma3_r32_full and mamaylm_r32_full, I folded the verified validation solutions into the training dataset so both models learned from the full training set plus synthetic data. On test.csv, I combined both fine-tuned models using a 7-pass execution-verified weighted vote across greedy PAL, sampled PAL, and greedy CoT generations, giving slightly higher weight to sandbox-verified clean PAL outputs and using CoT passes for diversity and fallback safety. My two final Kaggle submissions were sub_gemma3_r32_sc4.csv from the single-model Gemma-3 vote, which scored 0.99812 on the Public Leaderboard and 0.99719 on the Private Leaderboard, and sub_ensemble_gemma3_mamay_7way.csv from the cross-model Gemma-3 and MamayLM ensemble, which scored 1.00000 on the Public Leaderboard and 1.00000 on the Private Leaderboard.

To reproduce, install dependencies from pyproject.toml with uv sync, place the competition CSVs in data/, and run notebooks/01_eda_and_prompting.ipynb, notebooks/02_distillation_and_finetuning.ipynb, and notebooks/03_final_inference_and_submission.ipynb in sequence.

## 6. Conclusion and References

Letting the model write Python code solved the arithmetic weakness of 4B models, while cleaning false-positive teacher scripts, balancing synthetic coverage across all 29 skills, and voting across fine-tuned Gemma-3-4B-IT and MamayLM-4B-IT closed the remaining gap to 1.000 on both Public and Private Leaderboards on a single laptop GPU.

- Marta Sumyk and Oleksandr Kosovan. Ukrainian School Math with Small LLMs, HW4, UCU AI 2026, Kmit Math 5. Kaggle, 2026. https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026
- Google, Gemma-3-4B-IT and unsloth/gemma-3-4b-it-unsloth-bnb-4bit.
- INSAIT Institute, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0.
- Qwen Team, Qwen3-4B.
- Unsloth, Hugging Face TRL, and PEFT.

---

## Appendix: Error Taxonomy and Figures

Table A1. Validation Error Breakdown on the 306-Problem Split

| Model and Strategy | Arithmetic or Reasoning | Grade-5 Misconception | Format Mismatch | PAL Code Error |
| :--- | :---: | :---: | :---: | :---: |
| Gemma-3-4B-IT, Zero-Shot | 128 | 8 | 3 | 0 |
| Gemma-3-4B-IT, Few-Shot CoT | 73 | 8 | 4 | 0 |
| Gemma-3-4B-IT, CoT | 42 | 7 | 4 | 0 |
| Gemma-3-4B-IT, Python PAL | 13 | 4 | 3 | 4 |
| MamayLM-4B-IT, Zero-Shot | 150 | 12 | 2 | 0 |
| MamayLM-4B-IT, Few-Shot CoT | 71 | 16 | 4 | 0 |
| MamayLM-4B-IT, CoT | 49 | 9 | 4 | 0 |
| MamayLM-4B-IT, Python PAL | 44 | 3 | 2 | 2 |

![Validation Accuracy Progression](images/ablation_progression.png)

![Prompting Strategy Comparison](images/prompting_comparison.png)

![Per-Skill Prompting Accuracy Heatmap](images/per_skill_heatmap.png)

![Error Taxonomy on Validation Split](images/error_taxonomy.png)
