# Cluster B: looped / recurrent-depth / weight-tied transformer LMs at scale

Agent: B-looped-lm. Session date 2026-12-01. All seeds verified to exist. No paper text (FULL/PARTIAL) was readable: arXiv, OpenReview and HF are blocked, and proceedings.mlr.press and proceedings.neurips.cc did not resolve. Evidence therefore comes from search-snippet abstracts plus official GitHub READMEs/code. **Every number below is snippet- or README-level, not table-verified.** The web-search budget (shared across agents) ran out mid-run, so several draft-review leads (Closing the Loop ablations, Loopies R-sweep, Done Right I hierarchy ablation) could NOT be checked.

## Papers handled (30 notes)

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 1807.03819 | Universal Transformers | ABSTRACT | yes | Shared block + per-position ACT; +0.9 BLEU WMT14, LAMBADA SOTA (no matching stated) |
| 2301.13196 | Looped TF as programmable computers | ABSTRACT | yes | Hand-set looped 13-layer TF emulates an instruction-set computer |
| 2311.12424 | Looped TF learn learning algorithms | ABSTRACT+README | yes | ICL regression with <10% params of standard TF |
| 2409.15647 | Looped TF length generalization | ABSTRACT | yes | Adaptive #loops ∝ length → length generalization (n-RASP-L) |
| 2502.17416 | Reasoning with latent thoughts | ABSTRACT | yes | k⊗L ≈ kL⊗1 on reasoning; LM: worse ppl, reasoning near iso-FLOP |
| 2502.05171 | Huginn | ABSTRACT+README(+code) | yes | 3.5B / 800B tokens; concat+adapter injection; random state init; truncated BPTT |
| 2507.10524 | Mixture-of-Recursions | ABSTRACT+README | yes | Token-level recursion routing; better ppl at equal train FLOPs; ≤2× throughput |
| 2410.20672 | Relaxed Recursive TF | ABSTRACT | yes | Convert LLM to looped block + depth-wise LoRA |
| 2510.25741 | Ouro / LoopLM | ABSTRACT+README (project-page source) | yes | 1.4B/2.6B ×4 loops, 7.7T tokens; "matches up to 12B" vs third-party models |
| 2511.07384 | Retrofitted recurrence | ABSTRACT+README | yes | Prelude/loop/coda from pretrained LMs; curriculum + healing |
| 2507.02199 | Latent CoT? (Huginn probe) | ABSTRACT+README | yes | Little interpretable latent CoT; marginal gains from more recurrence |
| 2604.11791 | Mechanistic analysis of looped LMs | ABSTRACT | yes | Per-layer cyclic fixed points; stable >100 unseen recurrences |
| 2607.16051 | Loop the Loopies! | ABSTRACT | yes | Layer-loop MoE R=2; beats wall-clock-matched 30B-A3B after ~600B tokens |
| 2610.00673 | Closing the Loop | ABSTRACT | yes | 310B-token recipe; iso-param win, iso-inference-FLOP only "approaches" 3.9B dense |
| 2610.23036 | Looped Done Right I | ABSTRACT | yes | Sandwich topology +12 MATH500 over full-stack loop; injection is a trade-off |
| 2610.06833 | Looped Done Right II | ABSTRACT | yes | Fixed points → truncated BPTT, terminal-KV, 3× smaller KV at equal quality |
| 2605.26733 | STARS (stabilizing recurrent dynamics) | ABSTRACT | yes (extended search) | Stable fixed points; 100% arithmetic at any depth; math 74.18 @4 → 65.55 @8 |
| 2604.12946 | Parcae | ABSTRACT+README | yes | Spectral-norm-constrained injection; looping scaling laws |
| 2604.21106 | Iso-depth scaling laws | ABSTRACT | yes | φ=0.46: a recurrence is worth < a unique layer; 0.65 with hyperconnections |
| 2605.07721 | MELT | ABSTRACT | yes | One gated KV cache shared across loops, fine-tuned from Ouro |
| 2610.25004 | UpLoop (gated loop, post-training) | ABSTRACT | yes (extended search) | Breaks R=2 saturation; +6.17% avg on 20 benchmarks at R=3 from Qwen3-4B |
| 2610.42030 | There Is No Free Loop | ABSTRACT | discovered | Post-hoc loops pay only for small models under fixed param budget |
| 2605.09165 | Sparse layers critical | ABSTRACT | discovered | Dense looped scale worse; looped MoE scale better than standard |
| 2604.21254 | Hyperloop | ABSTRACT | discovered | Middle-block loop + hyperconnections beats depth-matched TF with ~50% params |
| 2606.04438 | LoopMoE | ABSTRACT | discovered | Params+per-token-FLOP-matched win over vanilla MoE, 8/9 benchmarks, +>1 pt |
| 2608.11233 | Retrofit at two budgets | ABSTRACT | discovered | Qwen2.5-0.5B retrofit extrapolates to ~1.5× trained depth |
| 2610.41720 | UpLoop (upcycling pretraining) | ABSTRACT | discovered | Train-FLOP/param/token-matched: 22.99→27.52 avg at 1.3B |
| 2608.18222 | Think Shallow, Solve Deep | ABSTRACT | discovered | Settling vs drifting operator dynamics predict test-time depth safety |
| 2605.18797 | Fully Looped Transformer | ABSTRACT | discovered | Gradient oscillation + residual explosion; parameter-free fixes |
| 2605.20670 | LT2 | ABSTRACT | discovered | Linear-time mixers in loop; hybrid 61.4 vs 59.3 avg zero-shot |

Counts: ABSTRACT+README 8; ABSTRACT 22; FULL/PARTIAL 0; UNVERIFIED-ID 0.

Seen as titles only (CITED-ONLY, no notes written): FlashLoop 2609.29812; The Surprising Effectiveness of Shared Memory in Looped TF 2610.02383; Loopback Transformer 2611.07226; How Much Gradient Does Truncated Backprop Lose 2610.28871; Looping Beyond Twice (looped MoE) 2610.01153; Scaling Laws for Looped MoE 2609.40316; How to Loop MoE 2609.35751; Tying the Loop 2606.16825; Training-Free Looped Transformers 2605.23872; Allocating Recurrent Compute 2608.18230; How to Loop Your Transformer 2610.40325; Looped LMs Improve Compositional Tool Calling 2608.18171; WaveFront Decoding 2609.23033; Stability and Generalization in Looped TF 2604.15259; LayerNorm as Implicit Gain Control 2607.10681; A Tilted Bowl Is Not a Slippery Slope 2609.39277; Two-Scale Latent Dynamics 2509.23314; Beyond Depth Truncation 2609.19934; Chain-of-Thought and Compressed Looped TF 2605.30757.

## What compute is matched in each headline claim

| claim | what is matched | what is NOT matched |
|---|---|---|
| Ouro "1.4B/2.6B match up to 12B" | nothing controlled; third-party models, different data | inference FLOPs (Ouro runs 4×), data |
| Huginn "up to 50B-param-equivalent compute" (HF summary) | an inference-FLOP equivalence, no trained baseline | — |
| Saunshi k⊗L vs k⊗1 / kL⊗1 | both iso-param and iso-FLOP baselines | — (LM: loses ppl at iso-FLOP, reasoning close) |
| MoR | equal training FLOPs (abstract); throughput "at similar accuracy" (README) | stored params smaller |
| Parcae "matches 2× size", −6.3% ppl | params + data matched | FLOPs (looped spends more) |
| Iso-depth law φ=0.46 | effective depth (≈ per-token FLOPs) | stored params; training compute reported (410M r=4 ≈ 580M quality, 1B cost) |
| Hyperloop | depth matched; ~50% fewer params | — |
| Loopies | measured optimizer-step WALL-CLOCK | nominal FLOPs (~1.42× baseline per secondary review of Table 1) |
| Closing the Loop | same data; iso-param twin AND iso-inference-compute 3.9B dense | — |
| Done Right I | logical depth / FLOPs; 730M params, 336B tokens | resident params (looped 75% fewer than 112-layer MoE) |
| Done Right II | KV memory (3× smaller at equal avg) | — |
| LoopMoE | total params + per-token FLOPs + active sublayer ratio | — |
| UpLoop 2610.41720 | final params, tokens, training FLOPs | inference FLOPs (not stated) |
| No Free Loop | iso-param twin and iso-inference-compute | — |

## Established / contested / hype (evidence strength in brackets)

Established (moderate, multiple independent abstracts agree):
- At matched stored parameters, looped models beat non-looped twins: Saunshi, Parcae, Closing the Loop (iso-param), Hyperloop.
- At matched per-token inference FLOPs or effective depth, a non-shared dense model is level or ahead on quality. Iso-depth φ=0.46 (2604.21106); Closing the Loop only "approaches" a 3.9B dense model at matched inference compute; Done Right I's FLOP-matched 112-layer MoE leads most tasks; No Free Loop finds a larger model is the better use of inference compute for training-free loops; Saunshi finds worse perplexity at iso-FLOP. The looped benefit is mainly memory/resident parameters.
- Looping beyond the trained depth degrades in standard LMs: Ouro's own page shows 6-benchmark average 72.39 → 69.87 (1.4B) and 77.44 → 76.44 (2.6B) from T=4 to T=8; STARS reports base Ouro-1.4B and SFT degrade beyond training depth. [moderate]
- Stability needs explicit design: residual explosion and injection instability (Parcae, Fully Looped TF 2605.18797, Done Right II exit-norm ablation, STARS normalization analysis). [moderate]

Contested:
- Input injection (see Conflicts).
- Whether MoE rescues looping: positive in 2605.09165, LoopMoE (+>1 pt at matched params and FLOPs), Loopies, Done Right I MoE study. But Done Right I's FLOP-matched 112-layer MoE still leads most tasks. [weak-moderate]
- Value of recurrence count beyond 2: Loopies uses R=2; UpLoop 2610.25004 claims to break the "commonly observed saturation at two loops". [weak]
- Test-time depth scaling: Huginn's latent-reasoning claim vs 2507.02199 (marginal gains, no interpretable latent CoT). Fixed-point methods (STARS: 100% arithmetic at any depth; Mechanistic 2604.11791: stable >100 unseen recurrences; Think Shallow: settling operators depth-safe) show extrapolation is achievable on synthetic tasks, not yet on LM math (STARS still 74.18 → 65.55 from 4 to 8 steps). Retrofit 2608.11233: ~1.5× trained depth on a synthetic task. [moderate on synthetic, weak on LM]

Hype risk:
- "Ouro 1.4B/2.6B match 4B/8B/12B" is uncontrolled (different data, 4× inference FLOPs). On Ouro's own tables Ouro-1.4B trails Qwen3-4B on MMLU (67.35 vs 73.19) and Ouro-2.6B trails Qwen3-8B on MMLU (74.60 vs 76.63) and GSM8K (81.58 vs 83.09).
- "Loopies compute-matched" means wall-clock, not FLOPs.
- "Huginn ≈ 50B parameters" is an HF-summary compute equivalence, not a trained comparison.

## Controlled comparisons found (looped vs matched baseline)

1. 2604.21106 iso-depth: r=4, a 410M looped model ≈ 580M non-looped quality at 1B-non-looped training cost; φ=0.46 (0.65 with hyperconnections). Matching: effective depth. Provenance: abstract snippet.
2. 2610.00673: looped 1.4B vs identically trained dense twin (iso-param) — draft says it wins on all 12 benchmarks [not verified]; at matched inference compute it "approaches" the 3.9B dense model on math/reading with 36% of params (HF snippet). Looped Qwen3-1.7B-Base beats an identically continued dense baseline on every benchmark (abstract).
3. 2610.23036: sandwich vs full-stack loop at 730M / 336B tokens / fixed logical depth: MATH500 20.80 → 32.80; DROP +~2.6 (alphaXiv snippet). MoE 500B tokens: Huginn-style 53.40 vs Ouro-style 49.80 MATH500, 8/10 wins; vs FLOP-matched 112-layer FF MoE: tie on MATH500, FF leads most others (snippet).
4. 2606.04438 LoopMoE vs Vanilla MoE (params + per-token FLOPs matched): 8/9 benchmarks, +>1 avg at 3B; persists at 9B (abstract).
5. 2610.41720 UpLoop vs dense (params, tokens, training FLOPs matched): 22.99 → 27.52 avg over 22 tasks at 1.3B (abstract).
6. 2607.16051 Loopies vs reproduced Qwen3-like 30B-A3B (800B tokens, wall-clock matched): overtakes after ~600B tokens; 261.53 vs 189.65 TFLOPS/s (snippets).
7. 2610.06833: 1.6B looped beats a 4-block TF by 17.5%, within 2.4% of a 12-block TF needing 3× memory (HF snippet); learned prior with 3× smaller KV matches full-cache fixed-depth average (abstract).
8. 2502.17416: k⊗L ≈ kL⊗1 and ≫ k⊗1 on synthetic reasoning; LM worse ppl at iso-FLOP (snippets, no numbers).
9. 2604.12946 Parcae: −6.3% val ppl vs prior looped models, params+data matched (abstract).
10. Ouro (project page) internal: 1 loop ≈ 40% MMLU vs 4 loops 67.35%; learned exit ≈ 66% at 2.5 loops; last-loop-only KV: GSM8K 78.85 vs 78.92, MATH-500 80.40 vs 82.40.

## Conflicts and open questions

- Input injection. Huginn (code) re-feeds the embedding every step via concat + linear adapter; Parcae keeps injection but constrains its spectral norm to stop residual explosion; Done Right II traces amplification to the injection interface; Done Right I finds injection helps knowledge/context tasks but costs MATH500 −3.60 (secondary snippet); Closing the Loop's conversion recipe relies on a single learned input-mixing scalar (abstract). Draft lead (unverified here): Closing the Loop found concatenation-style re-injection raised loss by 0.12 in the from-scratch recipe. Net: injection is not uniformly good; its form (concat-adapter vs scalar mix vs spectrally constrained) and the task mix matter. No paper seen ran all forms under one recipe.
- Topology: Ouro model-loop vs Huginn sandwich vs Loopies/UpLoop layer-loop. Done Right I favors the sandwich over full-stack; nobody seen compared layer-loop vs sandwich under matched FLOPs.
- R=2 saturation (Loopies, UpLoop's framing) vs Huginn's 32+ recurrences and Ouro's 4.
- Retrofitting: positive (2511.07384, 2610.25004, 2608.11233, Closing the Loop conversion) vs "No Free Loop" (pays only for small models under fixed param budget). The retrofits seen do not clearly report iso-inference-FLOP baselines.
- Open: an iso-inference-FLOP AND iso-data comparison at >3B dense scale where looping wins on quality has not been seen; LoopMoE (+~1 pt) is the closest.

## Access log

- github.com / raw.githubusercontent.com: WORK. Fetched: seal-rg/recurrent-pretraining (README + recpre/raven_modeling_minimal.py), raymin0223/mixture_of_recursions, mcleish7/retrofitting-recurrence, sandyresearch/parcae, Leiay/looped_transformer, wenquanlu/huginn-latent-cot, Ouro-LLM org and ouro-llm.github.io index.html source. 404: github.com/Ouro-LLM/Ouro, github.com/jysohn1108/Looped_TF.
- proceedings.mlr.press: FAILED (ENOTFOUND, host not allowed). proceedings.neurips.cc: FAILED (ENOTFOUND). After two failures the tool advised stopping, so papers.nips.cc, proceedings.iclr.cc, jmlr, www.semanticscholar.org and github.io pages were not tried. Search results show proceedings.iclr.cc hosts 2311.12424, 2410.20672, 2502.17416 and PMLR v306 hosts STARS; allowing those hosts would enable FULL reads.
- arXiv/OpenReview/HF: blocked by brief; not tried.
- WebSearch: shared per-turn budget exhausted near the end of this run; remaining leads unchecked.
- Seed verification: all 21 seeds confirmed. 2605.26733 and 2610.25004 needed extended search (standard search missed them). UT (ICLR) content only via search snippet.
