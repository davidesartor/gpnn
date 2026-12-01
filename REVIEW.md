# Depth as a variable: looped transformers, recurrent depth, diffusion and flow LMs

Review date 2026-12-01, covering work through Nov 2026. Corpus: 155 notes in `notes/`, with per-cluster summaries in `clusters/`.

> **Read this first: evidence level.** This review was meant to rest on full-text reads, but they could not be done. arXiv, Semantic Scholar, OpenReview, Hugging Face and every proceedings host were unreachable from this session (see `LOG.md`). The evidence base is:
> - **1 FULL** read (Liu 2025, the precursor to the Serial Scaling Hypothesis, obtained via the author's GitHub);
> - ~35 **ABSTRACT+README** notes (abstract snippets plus the official repo README/configs);
> - ~100 **ABSTRACT** notes (search snippets only);
> - ~18 **CITED-ONLY / UNVERIFIED-ID** entries.
>
> Every number below is author-reported and was read from an abstract snippet or a README, not from a paper table. Provenance is given as `[abs]` (abstract or search snippet), `[README]` (official repo), `[2nd]` (secondary source: blog, aggregator or third-party summary) or `[FULL]`. Treat this document as a **map plus a set of hypotheses to check against the full text**, not as settled findings. The search tool also paraphrases, so a number can be off by its rounding. Ablation details, error bars and the exact matching protocol are mostly *not* visible at this level.

---

## 1. The shared template

Almost every paper in the corpus is an instance of one loop:

```
x  -> prelude ->  [ z_{t+1} = f_θ(z_t, y_t, x) ] × K   (inner depth, weight-tied)
                    y_{t+1} = g_θ(z_{t+1}, y_t)          (answer / denoised estimate)
             repeated over N outer steps (deep-supervision steps / denoising steps / flow steps)
             with optional: carried state z across outer steps, a local (per-step) loss, a halting rule
```

| knob | meaning | who turns it |
|---|---|---|
| **K: inner depth** | weight-tied block applied K times per token per step | UT, Huginn (sandwich, 32+ recurrences), Ouro (4 loops), MoR (per-token K), Parcae, Loopies/UpLoop (layer loop R=2–3), LoopMDM / R-MDM / Looped UDLM / dLoop / ALoDLM (loop inside each denoising step), TRM n=4–6, HRM L_cycles |
| **N: outer steps** | sequential refinement steps, each producing an output | diffusion/flow denoising steps; TRM/HRM deep-supervision steps (N_sup=16); Looped Flows flow steps (8–128); EqR "depth" |
| **z: carried state** | latent passed between outer steps (not just the decoded tokens) | self-conditioning (Analog Bits), RIN, Loopholing, CSRR, MetaState, FRM, FMLM\*, Looped Flows, CoFRe (warm start), ALoDLM (unresolved-token latent), TRM/HRM (y, z detached between supervision steps) |
| **local loss** | a loss at each step instead of only at the end | TRM/HRM deep supervision; Looped Flows (per-noise-level, stop-grad); CoFRe (cross-step consistency); ALoDLM (weighted intermediate); Looped-DiT; Unrolled Flows (the opposite: final-answer loss through the rollout) |
| **halting** | data-dependent K or N | ACT (UT, HRM Q-head), PonderNet-style priors, TRM (halt sigmoid only), MoR router, Ouro learned exit, LoopMDM / Looped UDLM (convergence ε), R-MDM (entropy), ALoDLM (learned + τ), FPRM / CoFRe (fixed-point residual) |

The most important single distinction in the corpus is **K versus z**. One option deepens each step (loop K times inside); the other carries state between steps (K=1, but z persists). Both add serial compute, and both now have many papers. No paper in the accessible text compares them head to head at matched FLOPs (clusters A2 and A3 both flag this).

---

## 2. Per-cluster synthesis

### 2.1 Diffusion and flow LMs (clusters A1, A2, A3), the highest priority

**Established (moderate, abstract-level, several independent groups)**
- **Masked diffusion is less compute-efficient than AR on loss when compute-bound.** Nie et al. (2410.18514) report a ~16× training-compute gap for equal loss [abs]. Sahoo et al. (2602.15014) recover ~12% FLOP efficiency with a cross-entropy objective [abs]. Matching: training FLOPs.
- **Diffusion overtakes AR when unique data is scarce and repeated** (2507.15857, 2511.03276) [abs]. Matching: training FLOPs plus unique tokens (2507.15857); params plus unique data, FLOP basis not stated (2511.03276). Counterpoint (2510.04071, snippet only): token dropout explains much of this, and a regularised AR model behaves similarly.
- **Masked vs uniform:** von Rütte et al. (2512.10858) find similar loss when compute-bound, with uniform diffusion preferring more parameters and less data, up to 10B / 1e22 FLOPs [abs]. Uniform diffusion (Duo) is reported better on GSM8K at 1.7B despite worse perplexity (2602.15014) [abs]; the FLOP match for that GSM8K comparison was not visible.
- **Most competitive large dLLMs are converted from AR checkpoints** (LLaDA2.0, SDAR, DiffusionGemma). The same-parent comparisons that were found show a quality cost: DiffusionGemma 77.6 vs 82.6 MMLU-Pro against its AR parent Gemma 4 26B-A4B [abs: NVIDIA model card]; Gemini Diffusion vs Flash-Lite GPQA 40.4 vs 56.5 [abs: model page].
- **Looping inside the denoiser helps at fixed parameters.** At least four groups report this: LoopMDM (up to +8.5 GSM8K points, params-matched) [abs]; R-MDM; Looped UDLM; dLoop; CoFRe.
- **Looped denoisers reach a target NLL with fewer training FLOPs at ~125–170M:** LoopMDM up to 3.3× [abs]; Looped UDLM up to 2.8× (OWT) / 3.3× (FineWeb-Edu) [abs].
- **Adaptive inner-loop halting** keeps most of the gain with far fewer loops. Looped UDLM uses 26.0% / 34.8% fewer loops at equal accuracy [abs]; LoopMDM, R-MDM and ALoDLM report the same direction.
- **Carrying continuous state across denoising steps helps.** The line runs from self-conditioning in 2022 through RIN, Loopholing (Countdown4 45% → 56.3% [abs]), CSRR, MetaState and FRM to Looped Flows.
- **Flow LMs:** continuous flows over one-hot, simplex or embedding representations are competitive with discrete diffusion on Gen-PPL, and flow-map distillation gives usable 1–4-step text (FMLM, CFM, Scaling CFM at 1.7B / 2.1T tokens, FMLM\*). At equal NFE, FMLM\* beats FMLM at 1/2/4 steps on OWT gPPL: 113.91 / 93.66 / 73.86 vs 168.30 / 133.29 / 111.31 [README].

**Contested**
- **How many steps reasoning needs.**
  - Fluency needs few steps: Duo distillation goes from 1024 to 8 NFE; 2609.33947's sampler at 16 steps beats the standard one at 1024.
  - Error-free reasoning seems to need many: LLaDA's README says it is best at steps = response length; Feng et al. (2502.09622) show the sequence error rate needs steps at least linear in length in the worst case [abs]; 2602.23225 finds fast DLMs fall back to AR-like order.
  - Reviewer reading: the two claims are about different metrics (token-level/Gen-PPL vs sequence-level correctness) and do not contradict each other.
- **Does looping help language as much as puzzles?** R-MDM's big gains are on Sudoku and Countdown (Countdown-3 T=10: 92.4% vs 59.4% at L=3 [abs]). LoopMDM's GSM8K gains are at ≤170M. An independent toy MLX reimplementation of LoopMDM did not reproduce the quality gains [README, third-party]. Looped-DiT reports that naive looping fails in image DiTs without deep supervision [abs].
- **Self-conditioning at depth.** FRM reports that plain self-conditioning plateaus on Sudoku-Extreme (13.1% → 32.6% only) because of exposure bias, and that training on the model's own states (Fixed-Point Forcing) is needed [abs]. This weakens the simpler "self-condition and done" reading of Loopholing and SC-FMLM for long refinement chains.
- **Flow LMs on reasoning.** S-FLM still trails Duo on GSM8K at T=0.1 [abs]. 2610.09416 reports flow LMs beating MDLM at matched steps on Maze/Sudoku: Maze15 95% at 64 steps with 36.5% fewer params [abs].

**Hype risk**
- **Commercial throughput claims** (Mercury 1109 tok/s, Seed Diffusion 2,146 tok/s, Gemini Diffusion ~1479 tok/s) are at low batch on differing hardware with no FLOP or quality matching.
- **ALoDLM "beats Qwen3 AR"** (11-benchmark mean 1.7B: 65.5 vs 63.8; 8B: 80.3 vs 78.5 [README]) is *not* compute-matched. The model is itself converted from Qwen3. Its fairer number is GFLOPs/token at fixed GSM8K accuracy, 133.5 vs WeDLM 154.6 [README].
- **"Matched NFE"** comparisons (Looped UDLM gen-PPL, CSRR, FMLM\*) hide that a looped or state-carrying NFE costs more FLOPs.
- **Gen-PPL is gameable.** In the FMLM README, a 32-step distilled student (45.09) beats its own 1024-step teacher (62.23). A 1-step DFM-ESD reports gPPL 5.33 at entropy 0.26 [README].

### 2.2 Looped / recurrent-depth LMs at scale (cluster B)

**Established (moderate)**
- **At matched stored parameters, looped models beat their non-looped twins:** Saunshi et al. (2502.17416), Parcae (parameter- and data-matched vs Transformers [abs]; separately, up to 6.3% lower val ppl than prior large-scale looped models [abs]), Closing the Loop (iso-param), Hyperloop.
- **At matched per-token inference FLOPs or effective depth, a non-shared dense model is level or ahead.**
  - Iso-depth scaling law φ = 0.46, i.e. one recurrence is worth less than half a unique layer (0.65 with hyperconnections); r=4, 410M looped ≈ 580M non-looped quality at 1B-non-looped training cost [abs].
  - Closing the Loop only "approaches" a 3.9B dense model at matched inference compute, with 36% of the params [2nd].
  - Done Right I's FLOP-matched 112-layer MoE leads most tasks [2nd].
  - "No Free Loop" (2610.42030) finds post-hoc loops pay off only for small models [abs].
  - Saunshi et al. report worse LM perplexity at iso-FLOP [abs].
  - **So the robust benefit of looping is memory / resident parameters, not FLOP efficiency.**
- **The best FLOP-and-param-matched positive result found:** LoopMoE (2606.04438), +>1 point average on 8 of 9 benchmarks at 3B, persisting at 9B [abs]. UpLoop (2610.41720) reports 22.99 → 27.52 average over 22 tasks at 1.3B, matched on params, tokens and *training* FLOPs (inference FLOPs not stated) [abs].
- **Looping past the trained depth degrades on LM benchmarks.** Ouro's six-benchmark average goes 72.39 → 69.87 (1.4B) and 77.44 → 76.44 (2.6B) from T=4 to T=8 [README: project page]. STARS: 74.18 → 65.55 on math from 4 to 8 steps, while holding 100% on synthetic arithmetic [abs].
- **Stability needs explicit design.** Residual explosion and injection instability are reported by Parcae, Fully Looped TF (2605.18797), Done Right II and STARS.

**Contested**
- **Input injection** (see §3).
- **Recurrence count beyond 2.** Loopies uses R=2; UpLoop (2610.25004) says it breaks the "commonly observed saturation at two loops"; Huginn uses 32+ recurrences.
- **Does test-time recurrence produce latent reasoning?** 2507.02199 probes Huginn and finds little interpretable latent CoT and only marginal gains from more recurrence [abs]. Mechanistic work finds stable cyclic fixed points out to >100 unseen recurrences (2604.11791) [abs], so stability ≠ improvement.

**Hype risk**
- **Ouro "1.4B/2.6B match up to 12B":** the comparison is against third-party models on different data, at 4× inference FLOPs. On Ouro's own table, Ouro-1.4B trails Qwen3-4B on MMLU (67.35 vs 73.19), and Ouro-2.6B trails Qwen3-8B on MMLU (74.60 vs 76.63) and GSM8K (81.58 vs 83.09) [README: project page].
- **Loopies "compute-matched"** means optimizer-step *wall-clock*. A secondary source puts the block work at ~1.42× the baseline [2nd].
- **"Huginn ≈ 50B parameters"** is a compute equivalence quoted in an HF summary, not a trained comparison.

### 2.3 Small recursive reasoners (cluster C)

**Established (moderate)**
- **HRM's H/L hierarchy is not the active ingredient; outer-loop deep supervision is.**
  - ARC Prize analysis [2nd]: a similarly sized transformer comes within ~5 pp; hierarchy 35.7 → 39.0 vs deep supervision ~19 → 39.
  - Ge/Liao/Poggio (2510.00355) [abs].
  - TRM's simplification (7M, 2 layers; the Sudoku figure is the 5M MLP-T variant, attention variant 74.7) beats HRM (27M): Sudoku-Extreme 87.4 vs 55.0, Maze-Hard 85.3 vs 74.5, ARC-1 ~45 vs ~40, ARC-2 8 vs 5 [abs + snippets]. Not param-matched; TRM is smaller.
- **ARC scores depend on transductive puzzle-ID embeddings and augmentation voting.** 2512.11847: TRM gets zero accuracy without the puzzle ID; 1000-sample voting adds ~11 pp; most accuracy is already reached at the first recursion step [abs].
- **Public-eval numbers shrink on semi-private sets.** HRM: ~41% → 32% on ARC-1, 2% on ARC-2 [2nd: ARC Prize]. The TRM README warns that ARC-AGI-2 training data contains some ARC-AGI-1 eval data [README].
- **Deterministic recursion gets stuck in bad fixed points, and test-time stochastic breadth fixes much of it on Sudoku.** Six groups:
  - Augmented HRM 54.5 → 96.9
  - PTRM 87.4 → 98.75 (same weights, K rollouts)
  - EqR >99 (breadth 128)
  - GRAM 97.0
  - Energy-guided 98.97 (K=128)
  - Looped Flows 97.9 (cluster-C summary only; not in notes/2609.11801.md)

  Almost none match inference FLOPs. The exception is FRM: the same 98.7% peak as EqR at 44× fewer inference FLOPs [abs; recorded only in cluster summaries, not in notes/2606.29150.md].

**Contested**
- **Does recursion depth itself matter?** For Sudoku, yes: Looped Flows goes 74.5 → 97.9 from 8 to 128 steps [abs, per cluster-C summary; not in the paper note]. For ARC, unproven: 2512.11847 finds accuracy mostly reached at step 1, and 2609.39967 finds the ACT budget barely helps on ARC/Maze.
- **ARC gains over TRM** are all public-eval, transductive and unverified on semi-private: Looped Flows 58.8 / 12.2 (ARC-1 / ARC-2) vs TRM 44.6 / 7.8 [abs]; GRAM 52.0 / 11.1 [2nd: author post]; DRM ~50.5 vs 45.7 [2nd, unverified].
- **Sudoku-Extreme is near saturation (>99%).** Further gains there are weak evidence.

**Hype risk**
- "Frontier LLMs score 0% on Sudoku/Maze" compares task-trained models with zero-shot general models.
- ARC-2 headline numbers (8 → 11.1 → 12.2%) are not comparable with ARC Prize Kaggle private-set scores.

### 2.4 Theory (cluster D)

**Established (abstract-level, multiple independent groups)**
- **Constant depth with log precision sits in TC0.** Depth or loops growing with n buys power:
  - Θ(log n) depth reaches regular languages and graph connectivity (2503.03961).
  - Polynomial padding plus O(logᵈ n) loops gives exactly FO-uniform TCᵈ (2505.18948).
  - Polynomial CoT gives exactly P; O(log n) CoT adds little (2310.07923).
- **Loops are not a superset of CoT.** Xu & Sato (2509.25239) separate them via stochastic sampling / approximate counting, where CoT wins. Zhang (2605.30757) separates them via memory when the loop carries a compressed state.
  - Rough synthesis: loops trade serial tokens for depth, while CoT supplies memory plus randomness.
- **Exchange rate (2610.25998):** a looped TF simulating a TM divides context by L, O(s/L), and generated tokens by L, O(t·s^{1/k}/L).

**Moderately supported (one FULL read)**
- **"Diffusion steps add no serial power" holds only for exact-score diffusion.** Liu's precursor paper [FULL] proves:
  - A TC0 score network computing the *exact* score of a noised distribution, sampled in the infinite-time limit, gives non-uniform TC0. The step count T = O(d²) is independent of n, because the TV bound has no n-dependence when ε_score = 0.
  - Conversely, a smooth non-score field is Turing-complete.
  - Blanket statements that "denoising steps add only constant serial compute" are therefore over-broad.

**Contested / open**
- **The approximate-score case:** the ICLR SSH version reportedly covers "good" scores; unread.
- **Discrete diffusion.** Liu conjectures TC0 "regardless of score network quality" [FULL]. Svete & Sabharwal (2510.13117) state that masked diffusion with log N steps recognises regular languages, and that constant steps give AC0 [abs]. These are a conjecture vs a theorem under different models: committed discrete tokens act as carried state between steps.
- **Learnability.** Every expressivity result is an existence proof. The learnability papers (2611.13594, 2605.28600) are CITED-ONLY.

### 2.5 Adaptive depth, halting and latent reasoning (cluster E, light, mostly CITED-ONLY)

- **Early exit over a fixed stack** (CALM; DeeBERT is encoder-only) hits two systems problems in autoregressive decoding: missing KV for exited tokens and idle batch compute. The MoR README presents weight-tied recursion with per-token routing as the fix, reporting "up to 2× greater inference throughput … at similar accuracy" [README].
- **PonderNet's geometric-prior KL** remains the reference template for learned halting (method read via a third-party implementation).
- **Continuous latent thought** (Coconut, 2505.12514): a 2-layer TF with D continuous-thought steps solves graph reachability, vs O(n²) steps for the best known discrete-CoT construction [abs + README]. The gain is parallel width per step (several frontiers in superposition), not fewer serial steps.
- **Not assessable here:** whether learned halting collapses at LM scale (the older draft claims exit-gate collapse in 2026 looped LMs; not re-verified).

---

## 3. Conflicts and open questions

1. **Serial Scaling Hypothesis (2507.12549) vs Unrolled Flow Models (2610.09759).** Verdict: **no formal conflict** (clusters C and D reached this independently; the SSH side rests on a FULL read of the precursor, the UFM side on snippets only).
   - SSH needs a TC0 backbone computing the *exact* (or "good") score.
   - UFM's construction is a hand-built 2-layer transformer field trained through latent rollouts with a final-answer loss. It is not a score field, so it falls on the "non-score ⇒ Turing-complete" side of Liu's own dichotomy.
   - UFM also reports that per-time-point-trained flow LMs do *not* benefit from extra steps, which is what SSH predicts.
   - 2610.19628 (abs) makes the bridge explicit: vanilla FM sampling adds constant sequential depth, and self-conditioning lifts it.
   - Open: how far from the score a model must drift to gain serial power.
2. **Input injection: helps or hurts?**
   - Huginn re-feeds the embedding at every recurrence (concat + adapter) [README/code].
   - Parcae keeps injection but must spectrally constrain it to stop residual explosion [abs].
   - Done Right I: injection helps knowledge/context tasks but costs ~3.6 MATH500 [2nd].
   - Closing the Loop's conversion relies on a single learned input-mixing scalar [abs]. The draft-only lead that concat-style injection raised loss by 0.12 is **unverified**.
   - The form of injection and the task mix matter, and no paper runs all the variants under one recipe.
3. **Loop inside a step (K) vs carry state across steps (z).** This is untested at matched FLOPs in diffusion/flow (A2, A3) and in recursive reasoners (C). It is the single most useful missing experiment.
4. **Depth vs breadth on puzzles.** Is the 87 → 99% Sudoku jump due to serial depth or to parallel samples plus a selector? Nobody separates them at matched FLOPs.
5. **Exposure bias in carried state.** FRM (Fixed-Point Forcing), FReDA (own drafts, detached), Looped Flows (stop-grad local losses) and CSRR (2-pass unroll) use different on-policy recipes. Which one scales is open.
6. **Uniform vs masked diffusion.** The Duo II README says "uniform beats masked"; von Rütte finds no clear loss advantage. Is uniform's GSM8K edge robust to FLOP matching?
7. **Extrapolation in depth.** It works on synthetic tasks (STARS 100% arithmetic; >100 stable recurrences) but not on LM math (Ouro, STARS). Is the gap about training stability or about the task?
8. **Theory ↔ practice.** Theory proves existence with loop counts growing with n. Practice trains with fixed small K (2–4), and extrapolation degrades. No paper seen measures whether trained looped LMs implement the log-depth constructions.
9. **Do theory and empirical papers cite each other?** **Untestable as a citation claim**, because there are no reference-list edges. On the stated/inferred relation graph (`graph/`, 265 edges, 97 stated):
   - Only 8 edges link cluster D with the empirical clusters, and 7 of those 8 go through theory papers filed under empirical clusters (2507.12549, 2610.09759, 2510.13117, 2502.17416).
   - D–empirical edge density (0.0048) is about the same as density between any two empirical clusters (0.0036). Both are ~24× below within-cluster density, and 81% of edges stay inside one cluster.
   - So the data fit "they barely interact", but the isolation is not specific to theory: every cluster is siloed. Hubs: TRM, HRM, FLM/FMLM, Huginn, Ouro.

---

## 4. Controlled-comparison table

Rows are results where a looped/diffusion/flow model is compared against a baseline with some stated matching. The **Matching** column is the key one. "—" means the matching is not stated in the accessible text. All provenance is abstract/README/secondary, not tables.

| # | Paper | Comparison | Result | Matching | Src |
|---|---|---|---|---|---|
| 1 | Nie et al. 2410.18514 | MDM vs AR loss scaling | ~16× compute gap at equal loss | train FLOPs | abs |
| 2 | Sahoo et al. 2602.15014 | MDM w/ CE objective vs MDM | +12% FLOP efficiency | train FLOPs | abs |
| 3 | von Rütte 2512.10858 | masked vs uniform | similar loss when compute-bound; uniform prefers params | train FLOPs | abs |
| 4 | Prabhudesai 2507.15857 / Ni 2511.03276 | DLM vs AR, repeated data | diffusion wins past critical compute | train FLOPs + unique data (Prabhudesai); params + unique data, FLOPs not stated (Ni) | abs |
| 5 | DiffusionGemma 2608.00146 | dLLM vs its AR parent | MMLU-Pro 77.6 vs 82.6 | same base/params; inference FLOPs — | abs |
| 6 | MDLM 2406.07524 | vs SEDD sampling time | 40.1 vs 127.1 s (T=5k) | equal steps, A5000, batch 1 | README |
| 7 | Khalil & Kundu (ICML 2026) | Dream/LLaDA vs Qwen2.5 | constraint satisfaction Pass@N ~98.7% vs ~31% | inference FLOPs per candidate | abs |
| 8 | LoopMDM 2605.26106 | looped vs same-size MDM | up to +8.5 GSM8K pts; same NLL with up to 3.3× fewer train FLOPs | params; train FLOPs | abs |
| 9 | Looped UDLM 2610.30066 | looped vs non-looped UDLM | up to 2.8× / 3.3× fewer train FLOPs to NLL; gen-PPL up to 9.8% lower | train FLOPs; NFE (not FLOPs) | abs |
| 10 | R-MDM 2606.18022 | L=3 loops vs 1 pass, Countdown-3 T=10 | 92.4% vs 59.4% | "iso-FLOP with fixed params" (ambiguous) | abs |
| 11 | CoFRe 2605.31215 | FP-MDLM/CoFRe vs MDLM, OWT | Gen PPL 830.8 → 375.6 → 101.8; params −38.8% | 96 block forward passes | README |
| 12 | ALoDLM 2610.04198 | GFLOPs/token at 93.25% GSM8K | 133.5 vs WeDLM 154.6 | inference FLOPs at fixed accuracy | README |
| 13 | FMLM\* 2607.00714 | FMLM\* vs FMLM, OWT gPPL, 1/2/4 steps | 113.91/93.66/73.86 vs 168.30/133.29/111.31 | equal NFE | README |
| 14 | Untied SC 2608.22244 | untied vs standard SC sampler, LangFlow 8-step | gPPL 531 → 62 | same model, same NFE | abs |
| 15 | 2610.09416 | FLM vs MDLM, Maze15 | 95% at 64 steps, 36.5% fewer params | steps (params not matched) | abs |
| 16 | Saunshi 2502.17416 | k⊗L vs kL⊗1 vs k⊗1 | k⊗L ≈ kL⊗1 ≫ k⊗1 on reasoning; LM ppl worse at iso-FLOP | iso-param and iso-FLOP | abs |
| 17 | Iso-depth 2604.21106 | looped vs unique layers | φ=0.46 (0.65 w/ hyperconnections); 410M r=4 ≈ 580M | effective depth (≈ per-token FLOPs) | abs |
| 18 | Parcae 2604.12946 | vs prior looped models | up to −6.3% val ppl | params + data | abs |
| 19 | Closing the Loop 2610.00673 | looped vs dense twin; vs 3.9B dense | iso-param win; "approaches" 3.9B with 36% params | iso-param; iso-inference-FLOP | abs/2nd |
| 20 | Done Right I 2610.23036 | sandwich vs full-stack loop (730M, 336B tok) | MATH500 20.80 → 32.80 | logical depth / FLOPs | 2nd |
| 21 | Done Right I 2610.23036 | looped MoE vs 112-layer FF MoE | tie on MATH500; FF leads most others | FLOPs | 2nd |
| 22 | LoopMoE 2606.04438 | vs vanilla MoE | 8/9 benchmarks, +>1 pt avg, 3B; persists at 9B | total params + per-token FLOPs | abs |
| 23 | UpLoop 2610.41720 | vs dense | 22.99 → 27.52 avg (22 tasks), 1.3B | params + tokens + train FLOPs | abs |
| 24 | Loopies 2607.16051 | vs Qwen3-like 30B-A3B, 800B tok | overtakes after ~600B tokens | wall-clock (≈1.42× block FLOPs, 2nd) | abs/2nd |
| 25 | Done Right II 2610.06833 | learned prior w/ terminal KV | matches full-cache avg with 3× smaller KV | KV memory | abs |
| 26 | Ouro 2510.25741 | 1 loop vs 4 loops (internal) | MMLU ~40% vs 67.35% | same model | README |
| 27 | TRM 2510.04871 | TRM (7M; 5M MLP-T on Sudoku) vs 27M HRM | Sudoku 87.4 vs 55.0; Maze 85.3 vs 74.5 | not matched (TRM smaller) | abs |
| 28 | ARC Prize (HRM) | HRM vs similar-size transformer, ARC-1 | within ~5 pp | params (approx.) | 2nd |
| 29 | Looped Flows 2609.11801 | vs same-arch TRM | ARC-1 58.8 vs 44.6; ARC-2 12.2 vs 7.8 | stored params; FLOPs — | abs |
| 30 | EqR 2605.21488 | vs equal-size TRM, Maze-Unique | 98.6 vs 89.4 | params; test-time compute not matched | README |
| 31 | FRM 2606.29150 | vs EqR peak, Sudoku-Extreme | 98.7% at 44× fewer inference FLOPs | inference FLOPs | abs (cluster summaries only; FRM note lacks it) |
| 32 | CMM 2603.22871 | 5M CMM vs 5M TRM, Sudoku | 93.7 vs 87.4 | params | abs |
| 33 | PTRM 2605.19943 | TRM vs TRM + K rollouts | 87.4 → 98.75 | same weights; inference not matched | abs |
| 34 | CGAR 2511.08653 | depth curriculum vs fixed-depth TRM | 86.02 vs 86.65 at 1.71× less training time | train wall-clock | abs |

**Pattern across the table.**
- The rows that match **inference FLOPs** are mostly 12, 17, 19, 21, 22 and 31 (plus row 8 only via LoopMDM's unquantified "comparable per-step compute" claim).
- Among the clearly matched LM rows, only LoopMoE (22) is a clean looped win, and it is small (~1 pt).
- Rows 17, 19 and 21 are ties or losses for looping. Row 12 compares against another diffusion model, not AR. Row 31 is a puzzle task.
- The large looped wins (rows 10, 26, 29, 33) are matched on parameters or the same weights, not on inference compute.

---

## 5. Reading path for a newcomer (~12 papers, in order)

1. **Universal Transformers** (1807.03819): the weight-tied block plus ACT; the template's origin.
2. **Merrill & Sabharwal, "A Little Depth Goes a Long Way"** (2503.03961): why depth growing with n matters (regular languages, connectivity).
3. **Saunshi et al., Reasoning with Latent Thoughts** (2502.17416): the iso-param vs iso-FLOP distinction in its cleanest form.
4. **Huginn** (2502.05171): recurrent depth at 3.5B, the sandwich topology, input injection; read with **2507.02199** for the sceptical probe.
5. **Ouro** (2510.25741): the scaled looped LM and its headline claims; read the matching critically (§2.2).
6. **Iso-depth scaling laws** (2604.21106): the exchange rate between a recurrence and a unique layer (φ).
7. **HRM** (2506.21734), then **TRM** (2510.04871): small recursive reasoners and the deep-supervision template; then **2512.11847** on what actually drives TRM's ARC score.
8. **MDLM** (2406.07524): masked diffusion as a weighted MLM; the baseline for everything in A2.
9. **LoopMDM** (2605.26106): looping inside the denoiser (knob K in diffusion).
10. **Self-conditioning / Analog Bits** (2208.04202), then **Flow Reasoning Models** (2606.29150): carried state z across steps, and why naive self-conditioning saturates.
11. **Thinking with Looped Flows** (2609.11801): a stateful denoiser with local losses, unifying TRM and flows.
12. **Serial Scaling Hypothesis** (2507.12549) with **Unrolled Flow Models** (2610.09759): the limit of diffusion steps and how carried state / rollout training escapes it.

---

## 6. What a full-text pass must check first

These are the claims that matter most and are weakest here:
- The matching protocol behind LoopMDM's "+8.5 GSM8K" and R-MDM's "iso-FLOP" (rows 8, 10).
- The Closing the Loop and Done Right I injection ablations and the iso-inference-FLOP tables (rows 19–21), all currently from secondary snippets.
- The Looped Flows vs TRM inference FLOPs (row 29) and whether FRM's 44× compares like with like (row 31).
- The ICLR SSH theorem's approximate-score statement.
- Ouro's and Loopies' exact baselines.
- Every CITED-ONLY paper in cluster E.
