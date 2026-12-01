---
id: icml2026-khalil-inference-frontiers
title: "Task-Dependent Inference-Compute Scaling Frontiers: Diffusion vs. Autoregressive Language Models"
authors: Khurram Khalil, Ripan K. Kundu
affiliations: not seen
date: 2026
venue: ICML 2026 (virtual listing https://icml.cc/virtual/2026/72340)
url: https://icml.cc/virtual/2026/72340
read_status: ABSTRACT
sources_used: [WebSearch "Task-Dependent Inference-Compute Scaling Frontiers diffusion autoregressive Khalil Kundu"]
cluster: A1-diffusion-lm
---
- One-sentence claim: Inference-compute scaling of diffusion vs AR LMs is task dependent; on constraint-satisfaction tasks diffusion keeps improving with compute while AR plateaus.
- Method: quality-vs-FLOPs curves (FLOPs per candidate, Pass@N) for Qwen2.5 (AR) vs Dream, LLaDA (diffusion) on sequential-reasoning and constraint-satisfaction workloads.
- Key results (abstract via snippet): constraint satisfaction Pass@N: AR plateaus ~31%, diffusion reaches ~98.7%; attributed to avoiding early-commitment traps. Sequential-reasoning results not seen. Matching: inference FLOPs (per candidate). Model sizes not stated in accessible text.
- Limitations: reviewer: no arXiv ID found; abstract only; Pass@N with many candidates is a weak proxy for single-shot reasoning.
- Relations: consistent with Kim et al. ordering result [2502.06768] (inferred).
- Code/weights: unverified.
