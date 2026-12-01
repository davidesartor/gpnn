---
id: gemini-diffusion
title: "Gemini Diffusion (model page, no paper)"
authors: Google DeepMind
affiliations: Google DeepMind
date: 2025-05
venue: product/model page (deepmind.google/models/gemini-diffusion)
url: https://deepmind.google/models/gemini-diffusion/
read_status: ABSTRACT
sources_used: [WebSearch "Gemini Diffusion DeepMind experimental text diffusion model benchmarks Gemini 2.0 Flash-Lite tokens per second"]
cluster: A1-diffusion-lm
---
- One-sentence claim: An experimental text diffusion model roughly on par with Gemini 2.0 Flash-Lite with much faster sampling.
- Method: not disclosed.
- Key results (DeepMind model page table via snippet; Gemini Diffusion vs Flash-Lite): LiveCodeBench 30.9 vs 28.5; AIME 2025 23.3 vs 20.0; GPQA Diamond 40.4 vs 56.5; Global MMLU (Lite) 69.1 vs 79.0; HumanEval 89.6 vs 90.2; MBPP 76.0 vs 75.8. Speed 1479 tok/s excluding overhead, ~0.84 s overhead. Matching: not stated (sizes undisclosed).
- Limitations: reviewer: large gaps on knowledge/reasoning (GPQA -16, Global MMLU -10) vs near-parity on code; no technical report.
- Relations: DiffusionGemma [2608.00146] builds on this research (stated in Google blog snippet).
- Code/weights: none.
