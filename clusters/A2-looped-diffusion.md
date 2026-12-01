# Cluster A2: looped diffusion (where diffusion meets recurrence)

Scope: looped/recursive diffusion denoisers, stateful denoisers carrying a latent across denoising steps, self-conditioning, fixed-point/equilibrium formulations of denoising, serial-compute limits of diffusion.

Evidence level for the whole cluster: no paper text was fetched (arXiv, openreview, HF, proceedings and project-page hosts all unreachable). Everything below comes from search snippets/abstracts (via a summarising search tool) and, where marked, official GitHub READMEs. Treat all numbers as author-reported and unreplicated.

## Papers handled

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 2605.26106 | LoopMDM | ABSTRACT | seed ID verified | Loop early-middle layers of an MDM denoiser; random loop count; +8.5 GSM8K pts (params-matched); 3.3x fewer train FLOPs to same NLL |
| 2606.18022 | R-MDM (Recursive Scaling in MDMs) | ABSTRACT | seed ID verified | Apply whole denoiser L times per step; L loops ≈ L x params on Sudoku/Countdown; entropy-guided loops+commit |
| 2605.31215 | FP-MGM / CoFRe | ABSTRACT+README | seed ID verified | DEQ fixed-point middle block + cross-step consistency loss + warm-start (3SR) across steps |
| 2610.04198 | ALoDLM | ABSTRACT+README | seed ID verified | Per-token adaptive inner loop (max 4) in Qwen3-converted dLLM; persistent latent for unresolved tokens; beats Qwen3 AR avg at 1.7B/8B |
| 2610.30066 | Looped UDLM | ABSTRACT | seed ID verified | Looping a Duo++ (uniform-state) denoiser: 2.8x/3.3x train-FLOP efficiency; adaptive looping saves 26–35% loops |
| 2606.08357 | FReDA (Forward-Free DLM, BPTT-free looped refinement) | ABSTRACT | seed ID verified | Draft-space looped refinement with no forward noising; earlier passes detached |
| 2510.19304 | Loopholing (LDDM) | ABSTRACT+README | verified | Deterministic continuous latent carried across steps, trained via self-conditioning |
| 2610.30068 | Loopholing All the Way | ABSTRACT | verified (title via snippets) | Pure self-conditioning: continuous across all steps, decode once at end |
| 2208.04202 | Analog Bits / self-conditioning | ABSTRACT | verified | Origin of self-conditioning (feed back previous x0 estimate) |
| 2212.11972 | RIN | ABSTRACT | verified | Latent self-conditioning: warm-start latent tokens across diffusion steps |
| 2210.12867 | DEQ-DDIM | ABSTRACT | verified | Whole DDIM chain as a joint fixed point; parallel solve |
| 2609.40305 | Looped-DiT | ABSTRACT | verified | Naive looping fails in T2I DiT; deep supervision + self-modulating attention fix it |
| 2610.05538 | LiFT | ABSTRACT (secondary only) | verified ID/title | Looped flow DiT with per-loop straight-path targets; ImageNet FID claims secondhand |
| 2607.00714 | Self-conditioned FMLM / fixed-point flows | ABSTRACT+README | verified | Self-conditioning = fixed-point iteration; distil both axes into 1–4-step flow map |
| 2606.29150 | Flow Reasoning Models | ABSTRACT | verified | Self-conditioning closed at inference + Fixed-Point Forcing; Sudoku-Extreme 13.1→32.6% (SC) → ~99.5% (latest) |
| 2609.11801 | Thinking with Looped Flows | ABSTRACT | verified | Stateful denoiser (carried recurrent state) + per-step local loss, stop-grad; ARC-AGI-1 44.6→58.8% vs TRM |
| 2604.18839 | Denoising Recursion Models | ABSTRACT | verified | Corrupt target by one diffusion step, recover over k recursive steps; beats TRM on ARC-AGI |
| 2611.26275 | dLoop | ABSTRACT | verified | Shared loop block (layers 16–21) per denoising step before commit |
| 2611.32416 | CSRR | ABSTRACT+README | verified | Carry final hidden state to next step via extra cross-attention; LLaDA-8B |
| 2603.01331 | MetaState | ABSTRACT | verified | Persistent memory slots across steps on frozen LLaDA/Dream |
| 2507.12549 | Serial Scaling Hypothesis | ABSTRACT | verified | TC0-backbone diffusion cannot solve inherently serial problems |
| 2512.25014 | DLMs optimal parallel samplers | ABSTRACT | verified | Depth-d circuits generable in d DLM rounds |

Seen but not given notes (CITED-ONLY level): Register Tokens for bounded-state reasoning in DLMs (2609.16372; carried register hidden states across chunks), One-Step Diffusion Distillation via DEQ (2401.08639), Beyond Surface Reasoning / Parallel–Sequential Contradiction (2510.09544), Breaking Diffusion: Parallel Reasoning with Draft Refinement (2610.26542), Solve the Loop: Attractor Models (2605.12466). Equilibrium Reasoners (2605.21488) has a note from another cluster.

## Knob table for looped-diffusion papers (K inner depth, N denoising steps, z carried state, local loss, halting, matching)

| paper | K (inner) | N (outer) | z across steps | per-step/local loss | halting | what is matched |
|---|---|---|---|---|---|---|
| LoopMDM | mid-block x S, S~U{1..S_max} in training (S_max 12 per a citing paper; unconfirmed) | "hundreds" (3rd-party README) | no | not mentioned | adaptive loop count (12→~5 at eps 0.1, secondhand) | params (GSM8K); train FLOPs-to-NLL; "comparable per-step compute" vs deeper MDM |
| R-MDM | whole denoiser x L (L=3,5 in snippets) | T (5, 10 in snippets) | no | n/a | entropy-guided loops + commit | params (L≈L x params); "matched FLOPs" claim; steps |
| CoFRe | fixed-point solver iterations over shared block | budget in block forward passes (96) | yes (3SR warm start) | yes (cross-step consistency) | solver convergence (implicit) | block-forward-pass budget; params -38.8% |
| ALoDLM | prelude/core/coda, max 4 passes, per token | not stated | yes (latent of unresolved tokens) | yes (weighted intermediate supervision) | learned halting probs, tau commit, q stop | not compute-matched for quality; FLOPs/token and wall-clock at fixed accuracy |
| Looped UDLM | S ≤ 12, mean 6.50 or 5.72 in training | not accessible | no | no (objective unchanged) | adaptive per-sequence, eps 0.1 | train FLOPs-to-NLL; NFE for gen-PPL |
| dLoop | layers 16–21 shared loop | not accessible | not accessible | not accessible | not accessible | not accessible |
| FReDA | loop over drafts (outer) | — | draft tokens | final pass only (earlier detached) | not accessible | not stated |
| Looped-DiT (image) | 5 looped of 17 blocks | not accessible | no | yes (deep supervision) | no | params and compute |
| LiFT (image) | recurrent DiT core | not accessible | no | yes (straight-path per-loop target, secondhand) | no | dominance claim (fewer params & FLOPs) |

Carried-state-only papers (K=1): Self-conditioning 2208.04202 (z = x0 estimate), RIN (z = latent tokens), Loopholing (z = continuous latent, self-conditioning training), Loopholing All the Way (z continuous throughout), CSRR (z = final hidden state, 2-pass training), MetaState (z = memory slots), FRM (z = self-conditioning channel, Fixed-Point Forcing), Looped Flows (z = denoiser hidden features, per-step local loss with stop-grad).

## What is established / contested / hype

Established (moderate evidence: several independent groups, all author-reported, abstract-level):
- Adding a within-step loop to a masked or uniform diffusion denoiser improves quality at fixed parameters (LoopMDM, R-MDM, Looped UDLM, dLoop, CoFRe). Four independent groups report this.
- Looped denoisers reach a given validation NLL with fewer training FLOPs at ~125–170M scale (LoopMDM 3.3x, Looped UDLM 2.8x/3.3x). Two groups, same scale; abstract-level.
- Adaptive inner-loop counts recover most quality with far fewer loops (LoopMDM ~12→~5, Looped UDLM 26–35% savings, R-MDM entropy rules, ALoDLM learned halting). Consistent across four papers.
- Carrying continuous state across denoising steps helps (self-conditioning, RIN, Loopholing, CSRR, MetaState, FRM, Looped Flows). A long line back to 2022; strong agreement in direction, gains vary.

Contested / weak:
- Whether looping helps unstructured language modelling as much as it helps puzzles: R-MDM's gains are reported on Sudoku/Countdown; a third-party summary claims it was worse on Text8 (unverified). LoopMDM's GSM8K gains are at ≤170M.
- Naive looping: LoopMDM/Looped UDLM report plain random-depth looping works, while Looped-DiT (image T2I) reports naive looping "fails to consistently improve" and needs deep supervision. An independent toy MLX reimplementation of LoopMDM failed to reproduce quality gains (0.081 vs 0.235 at matched total compute, toy sum task), though it did reproduce rising mask-to-mask attention.
- Self-conditioning at depth: FRM reports self-conditioning plateaus (~1/3 Sudoku-Extreme) because of exposure bias, and needs training on own states (Fixed-Point Forcing). This conflicts with the simpler "self-condition and done" view of Loopholing/SC-FMLM, at least for long refinement chains.
- Serial limits: 2507.12549 (TC0-backbone diffusion can't solve inherently serial problems) vs 2512.25014 (DLM rounds match circuit depth). Assumptions not accessible; DEQ-DDIM shows deterministic chains can be parallel-solved. Looped denoisers raise per-step serial depth, which is the natural response to the first result, but no paper seen tests this directly.

Hype risk:
- ALoDLM "beats AR" is measured against published Qwen3 / other dLLMs with single-token commitment per pass, not compute-matched; the model is converted from Qwen3.
- "Matched NFE" (Looped UDLM gen-PPL, CSRR) hides that a looped or state-carrying NFE costs more FLOPs.
- CoFRe gen-PPL 830.8 → 101.8 is a very low-step regime against an MDLM baseline that is weak there; diversity/entropy not seen.

## Controlled comparisons found

| paper | comparison | numbers | matching | provenance |
|---|---|---|---|---|
| LoopMDM | looped vs same-size MDM | +8.5 GSM8K points (max) | params | abstract |
| LoopMDM | NLL vs training FLOPs | same NLL with up to 3.3x fewer train FLOPs; baseline GSM8K reached at ~43% train FLOPs | training FLOPs | abstract/snippet |
| LoopMDM | vs deeper non-looped MDM | "outperforms" (no numbers) | per-step compute | abstract |
| R-MDM | L loops vs single pass, Countdown-3 T=10 | 92.4% vs 59.4% RTR (L=3) | described as iso-FLOP with fixed params (ambiguous) | search snippet |
| R-MDM | Sudoku T=5 | VPR 65.2% → 93.6% (L=5) | same | search snippet |
| R-MDM | L loops vs larger model | ≈ L x params | params / FLOPs | abstract |
| Looped UDLM | train FLOPs to reach NLL | 2.8x (OWT), 3.3x (FineWeb-Edu) fewer | training FLOPs (steps x batch x cost at mean loops) | abstract/snippet |
| Looped UDLM | gen PPL | up to 9.8% lower | NFE (not FLOPs) | snippet |
| Looped UDLM | adaptive vs fixed 12 loops | equal accuracy, 26.0% / 34.8% fewer loops | accuracy | snippet |
| CoFRe | FP-MDLM/CoFRe vs MDLM, OWT | Gen PPL 830.8 → 375.6 → 101.8; params -38.8% | 96 block forward passes | README |
| CoFRe | vs MaskGIT-L, ImageNette | train time -48.6%, VRAM -50.7%, FID better at all budgets | sampling budget | README |
| ALoDLM | 11-benchmark mean | 1.7B: 65.5 vs Qwen3 63.8 vs SDAR 61.0; 8B: 80.3 vs 78.5 vs WeDLM 75.1 | not compute-matched | README |
| ALoDLM | GFLOPs/token at 93.25% GSM8K | 133.5 vs WeDLM 154.6 | inference FLOPs at fixed accuracy | README |
| ALoDLM | throughput | ~2.7x vLLM Qwen3-8B on GSM8K | wall-clock, single stream, 1 B200 | README |
| Looped-DiT | 260M looped vs 6.5x larger | better on T2I benchmarks, 4.9x less inference compute | params and compute | abstract |
| Loopholing | vs MGDM, Countdown4 | 45% → 56.3%; gen PPL up to -61% | not stated | abstract |
| FRM | discrete flow vs +SC, Sudoku-Extreme | 13.1% → 32.6% | not stated | snippet |
| Looped Flows | vs same-size TRM | ARC-AGI-1 44.6 → 58.8; ARC-AGI-2 7.8 → 12.2 | params (~7M) | abstract |
| SC-FMLM | FMLM* vs FMLM at 1/2/4 steps | gen PPL 113.91/93.66/73.86 vs 168.30/133.29/111.31 | sampling steps | README table |
| LoopMDM-mlx (3rd party) | toy sum task | LoopMDM 0.081 vs baseline 0.235 | matched total compute | third-party README |

## Conflicts and open questions
- Loop placement: LoopMDM loops a few early-middle layers; R-MDM loops the whole denoiser; ALoDLM loops the middle 16 layers of 8B; dLoop layers 16–21. No head-to-head seen.
- Inner loop vs carried state: no paper seen ablates "loop K times within a step" against "carry z across steps at K=1" at matched FLOPs. ALoDLM and CoFRe do both; LoopMDM, R-MDM, Looped UDLM do only the first; Loopholing/CSRR/MetaState only the second. This is the key open experiment for the review.
- Matching basis is inconsistent: params (LoopMDM GSM8K), training FLOPs (LoopMDM, Looped UDLM), NFE (Looped UDLM gen-PPL, CSRR, SC-FMLM), block passes (CoFRe), none (ALoDLM quality, FReDA). A FLOP-matched inference comparison of looped-K x N vs non-looped with K·N steps is missing in accessible text; R-MDM's "recursion substitutes for steps" is the closest.
- Exposure bias in carried state: FRM says self-conditioning saturates with depth and needs on-policy training (FPF); FReDA trains on own drafts with detached passes; Looped Flows uses stop-grad local losses; CSRR uses a 2-pass unroll. Which training recipe scales best is open.
- Halting signals differ: entropy (R-MDM, ALoDLM tau), learned halting probability (ALoDLM), convergence tolerance eps (LoopMDM, Looped UDLM), fixed-point residual / stability (CoFRe, FRM).
- Serial limits: whether looped denoisers escape the TC0 limit of 2507.12549 is asserted nowhere in accessible text.

## Access log
- WebSearch: works (standard and extended).
- github.com / raw.githubusercontent.com: works. Fetched: amazon-science/ALoDLM, andreamiele/fp-mgm, ahn-ml/lddm (README + algo.py), Ugness/self-conditioned-fmlm, zhongzero/Recurrent-DLLM, eigendash/loopmdm-mlx (third party).
- Not reachable (getaddrinfo ENOTFOUND, host not allowed): neurips.cc, icml.cc, proceedings.mlr.press, papers.nips.cc, aclanthology.org, www.cs.toronto.edu, sites.google.com, les1a.github.io (github.io project pages appear blocked too). arxiv/openreview/HF/semanticscholar API not tried per brief.
- All six seed IDs verified to exist with matching titles: 2605.26106, 2606.18022, 2605.31215, 2610.04198, 2610.30066, 2606.08357. None UNVERIFIED-ID.
- Overlap note: 2606.29150, 2609.11801, 2604.18839, 2212.11972, 2210.12867 may also be in scope for other clusters; notes here are tagged cluster A2.
