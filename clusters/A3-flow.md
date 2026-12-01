# Cluster A3: flow matching and flow models for language and reasoning

Agent: A3-flow. Date: 2026-12-01. All reads are at abstract/snippet level or README level. No paper full text was reachable (see the access log). Nothing here is FULL or PARTIAL.

## Papers handled

Notes written by A3 are in `notes/<id>.md`. Six IDs in scope already had notes from other clusters when A3 wrote its notes. A3 did not overwrite those notes. They are marked "(other cluster)" in the table.

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 2210.02747 | Flow Matching | ABSTRACT | yes | Simulation-free CNF training by regressing conditional path velocities; OT paths beat diffusion paths (no numbers seen) |
| 2209.03003 | Rectified Flow | ABSTRACT+README | yes | Straight-line velocity + reflow; CIFAR-10 FID 2.58 (1-RF), distilled 1-step 4.85 (2-RF) (README) |
| 2209.15571 | Stochastic interpolants (ICLR'23) | ABSTRACT | yes | Quadratic velocity loss from an interpolant's probability current |
| 2303.08797 | Stochastic interpolants (JMLR 2025) | ABSTRACT | yes | Unifying flows/diffusions; JMLR v26 paper 209 (snippet); jmlr.org blocked |
| 2211.15089 | CDCD (seed "??") (other cluster: A1) | ABSTRACT | yes: it is Dieleman et al.'s continuous diffusion for categorical data, which is not a flow paper | Ancestor of Euclidean-embedding LMs; score interpolation |
| 2402.04997 | Discrete Flow Models (Campbell et al.) | ABSTRACT | yes (title is "Generative Flows on Discrete State-Spaces") | CTMC flows; discrete diffusion is a special case; Multiflow |
| 2407.15595 | Discrete Flow Matching (Gat et al.) | ABSTRACT | yes | 1.7B; HumanEval 6.7/13.4 P@1/P@10 (abstract) |
| 2412.03487 | Kinetic-optimal discrete paths | ABSTRACT | yes | Velocities for any discrete path; general ELBO; beats mask path "even for text" |
| 2406.07507 | Flow Map Matching (Boffi et al.) | ABSTRACT | yes | Learn the two-time flow map; consistency/progressive distillation as special cases |
| 2505.18825 | How to build a consistency model (flow maps by self-distillation) | ABSTRACT | yes | Teacher-free flow-map learning; Lagrangian form most stable (survey snippet) |
| 2410.12557 | Shortcut models | ABSTRACT+README | yes | Step-size-conditioned FM; ImageNet DiT-XL FID 3.8/7.8/10.6 at 128/4/1 steps (README) |
| 2505.13447 | MeanFlow | ABSTRACT | yes | Average velocity; ImageNet-256 FID 3.43 at 1 NFE (abstract) |
| 2602.16813 | FLM / FMLM | ABSTRACT+README | yes | One-hot Euclidean flow LM; 1-step FMLM beats 8-step few-step discrete diffusion LMs, ~8.3x speedup |
| 2602.12233 | Categorical Flow Maps | ABSTRACT | yes (ICML 2026) | Simplex flow maps + ECLD self-distillation; LM1B 1-step Gen-PPL 274.87 (snippet) |
| 2604.09784 | Discrete Flow Maps | ABSTRACT | yes | Flow maps via mean denoiser on simplex; CE/KL losses |
| 2605.07820 | Scaling Categorical Flow Maps | ABSTRACT | yes | 1.7B, 2.1T tokens, 4-step generation with near-data entropy |
| 2605.11125 | S-FLM (hyperspherical) | ABSTRACT | yes | Rotations on sphere; closes GSM8K gap to MDLM/Duo at T=1 but not at T=0.1 |
| 2604.11748 | LangFlow | ABSTRACT | yes | Embedding diffusion as FM; PPL bound 30.0 LM1B / 24.6 OWT (abstract) |
| 2605.10938 | ELF | ABSTRACT (method snippets only) | yes | Self-conditioned embedded flow LM; teacher for FMLM* |
| 2606.24773 | Posterior Refinement / FMLM+ | ABSTRACT | yes | Any-order flow maps + inference refinement loop; "32x fewer NFEs" |
| 2606.27617 | Masked Language Flow Models | ABSTRACT | yes | Interpolant between masked and clean sequences; GSM8K/MT-Bench (no numbers) |
| 2607.00714 | Fixed-point flows / FMLM* (other cluster: A2) | ABSTRACT+README | yes | Self-conditioning = fixed-point iteration; 2-axis distillation; OWT 1-step gPPL 113.91 vs FMLM 168.30 |
| 2608.22244 | Untied self-conditioning | ABSTRACT | yes | Training-free sampler; LangFlow 8-step OWT gPPL 531 -> 62 |
| 2610.42018 | Asynchronous FMLM (seed flagged as suspicious) | ABSTRACT | yes at search level: arXiv abs/pdf/html URLs and the Awesome-list entry both show it | Tokenwise time schedules distilled to flow maps; SOTA 1-step on Sudoku, GSM8K (no numbers) |
| 2610.28559 | Lafa (Large Flow LMs) | ABSTRACT+README | yes | AR-initialised (Qwen) 0.5B/7B/8B blockwise flow LMs; 2.54x AR throughput at comparable quality |
| 2610.00497 | Gumbel Straight Flow | ABSTRACT (method snippet) | yes | Distil AR into a 1-step flow map via the Gumbel coupling |
| 2610.37115 | SERF | CITED-ONLY | ID and title only | n/a |
| 2606.29150 | Flow Reasoning Models (other cluster: A2) | ABSTRACT | yes | Self-cond + Fixed-Point Forcing; 44x fewer inference FLOPs at 98.7% Sudoku-Extreme |
| 2609.11801 | Thinking with Looped Flows (other cluster: A2) | ABSTRACT | yes | Stateful denoiser; ARC-AGI-1 44.6 -> 58.8 vs TRM |
| 2610.09416 | Efficient Reasoning with FLMs | ABSTRACT | yes | FLM beats MDLM at matched steps on Maze/Sudoku; Maze15 95% at 64 steps, 36.5% fewer params |
| 2610.19628 | Self-conditioning enables deep sequential reasoning in FM | ABSTRACT | yes | Vanilla FM sampling = constant sequential depth; self-cond lifts it to space-bounded TM |
| 2610.06666 | FLaRe (latent reasoning with FM) | ABSTRACT (secondary) | yes | ~97% of CoT GSM8K accuracy at ~1/4 latency (news snippet only) |
| 2610.05538 | LiFT (other cluster: A2) | ABSTRACT | yes. It is an image DiT, not a language model | Loop in depth, flow in time; per-loop targets |
| 2610.09759 | Unrolled Flow Models (other cluster: C; cross-reference only) | ABSTRACT | yes | Reachability proof; rollout training; ProsQA 97% |

Totals for A3-written notes (28): ABSTRACT 24, ABSTRACT+README 4 (2209.03003, 2410.12557, 2602.16813, 2610.28559), CITED-ONLY 1 (2610.37115). The 24 ABSTRACT notes include the weak ELF snippet note. No seed is UNVERIFIED-ID. Per-paper answers to the brief's three questions (recurrence in depth, how NFE is counted, what is matched) are in each note's "Method" bullet.

## Recurrence, NFE and what is matched across the cluster

- **No recurrence in depth (iteration only through integration steps):** FM, RF, interpolants, CDCD, DFMs (Campbell), DFM (Gat), kinetic-optimal, flow maps, Shortcut, MeanFlow, FLM/FMLM, CFM, Discrete Flow Maps, Scaling CFM, S-FLM, LangFlow, MLFM, aFMLM, Lafa, GSF. In all of these NFE equals the number of ODE, CTMC or flow-map steps, with one full network pass each. The training target is a per-time regression or cross-entropy at independently sampled t (FM-style), or a flow map between two times (distilled).
- **State carried across steps (self-conditioning):** ELF, LangFlow, Untied SC, FMLM* (fixed-point flows), Flow Reasoning Models, 2610.19628. Self-conditioning feeds the previous clean estimate back in, so the outer steps become a serial computation. FMLM* formalises this as a second, fixed-point axis and then distils it away. ELF* uses one evaluation per step, with the self-conditioning input zeroed (snippet).
- **Explicit recurrence or unrolling:** Looped Flows (stateful denoiser, local loss per step), Unrolled Flow Models (BPTT through a latent rollout over a sub-interval), and LiFT (a shared DiT core looped in depth, with per-loop targets along a continuous depth coordinate; images only).
- **How results are matched:** almost every flow-LM comparison I found is at **equal sampling steps (NFE)**. Parameter or FLOP parity is not stated in any accessible text, with these exceptions: FRM reports a 44x saving in inference FLOPs, LiFT reports parameter and FLOP reductions against a larger model (aggregator source), and 2610.09416 matches steps but not parameters.

## Established, contested and hype (evidence is at abstract/README level only)

- **Established (moderate; several independent groups and multiple READMEs):** Continuous flows over one-hot, simplex or embedding representations are now competitive with discrete diffusion on LM1B/OWT Gen-PPL. Flow-map distillation gives usable 1-4 step text generation. This line includes FMLM (README tables), CFM, Discrete Flow Maps, Scaling CFM (1.7B/2.1T) and FMLM* (README tables).
- **Supported but narrow (weak to moderate):** at equal NFE, FMLM* beats FMLM at 1, 2 and 4 steps on OWT gPPL (113.91 vs 168.30, 93.66 vs 133.29, 73.86 vs 111.31; README). In this case the fixed-point axis, distilled, helps. A training-free sampler fixes few-step self-conditioning collapse (LangFlow 531 -> 62 at 8 steps; abstract).
- **Contested:** whether these models are good at reasoning. S-FLM says earlier FLMs fail on GSM8K and that even S-FLM trails Duo at T=0.1, plateauing at about half of Duo's accuracy (snippet). MLFM and aFMLM claim reasoning gains (no numbers seen). 2610.09416 finds that FLMs beat MDLM on Maze and Sudoku at few steps. The evidence runs in both directions and is task-dependent.
- **Hype risk:** Gen-PPL is the headline metric almost everywhere. It can be gamed by low entropy, as the 1-step DFM-ESD in the FMLM* table shows (gPPL 5.33 at entropy 0.26). In the FMLM README, distilled FMLM at 32 steps (OWT 45.09) beats its own teacher FLM at 1024 steps (62.23). That suggests Gen-PPL is not a faithful quality measure here (reviewer). The 8.3x and 32x speedups are speedups in step count, not wall-clock measurements.
- **Theory thread (abstract-level):** 2610.19628 argues that vanilla FM sampling adds only constant sequential depth and that self-conditioning removes this limit. Unrolled Flow Models proves a reachability construction but notes that one hop per step comes from discretisation. Both say that more integration steps alone do not buy serial reasoning depth unless state is carried across steps or the model is trained through its rollout. This is the cluster's most direct contribution to the depth question.

## Controlled comparisons found

| paper | comparison | numbers | matching | provenance |
|---|---|---|---|---|
| 2602.16813 | FMLM vs FLM, LM1B | FMLM 1-step gPPL 119.34 vs FLM 8-step 243.36 | different NFE (1 vs 8); same data | README |
| 2602.16813 | FMLM 1-step vs 8-step few-step discrete DLMs | "exceeds 8-step quality", ~8.3x speedup | NFE | abstract snippet |
| 2607.00714 | FMLM* vs FMLM, OWT | 113.91/93.66/73.86 vs 168.30/133.29/111.31 at 1/2/4 steps | equal NFE; ~105M ELF-B backbone; baseline size not stated | README |
| 2608.22244 | untied vs standard self-cond sampler | LangFlow 8-step 531 -> 62; ELF-B 71 -> 43 | same model, same NFE | abstract snippet |
| 2610.09416 | FLM vs MDLM, Maze15 | FLM reaches 95% at 64 steps with 36.5% fewer params | steps matched; params not matched | abstract snippet |
| 2606.29150 | FRM vs next-best, Sudoku-Extreme | 98.7% peak matched with 44x fewer inference FLOPs | inference FLOPs | abstract snippet |
| 2609.11801 | Looped Flows vs TRM | ARC-AGI-1 44.6 -> 58.8; ARC-AGI-2 7.8 -> 12.2 | ~7M params (news snippet); compute not stated | snippets |
| 2610.28559 | Lafa vs AR | 2.54x throughput at comparable quality (IFEval/GSM8K/HumanEval avg) | quality-matched; hardware not stated | README / abstract |
| 2410.12557 | shortcut, 1 vs 128 steps | DiT-XL ImageNet-256 FID 10.6 vs 3.8 | same model | README |
| 2610.05538 | LiFT-L/2 vs DiT-XL/2 | -3.34 FID, ~60% fewer params, -52% inference FLOPs | not iso-compute | aggregator only |

## Conflicts and open questions

- **FRM vanilla baseline:** the abstract says naive discrete flows solve about 36% of Sudoku, while alphaXiv reports a vanilla model at 13.9% on Sudoku-Extreme. These are probably different settings; unresolved.
- **One-step text quality across flow-map papers** (CFM LM1B 274.87, FMLM 119.34, Coupling Models claims better than CFM) cannot be compared. Tokenisers, evaluator LMs and sequence lengths are not visible to me.
- **Open question:** is FMLM*'s fixed-point axis ("refine at fixed t") the same object as FRM's self-conditioned refinement and Looped Flows' stateful denoiser? I infer the link (reviewer). None of the abstracts I saw states it.
- **Open question:** does any flow LM give an iso-FLOP comparison against AR or masked diffusion? I found none.
- **Seed note:** 2211.15089 is CDCD (a continuous diffusion LM), not a flow paper. LiFT (2610.05538) is an image model.

## Access log

- WebSearch works and was the source for every ABSTRACT note.
- github.com works. I fetched the README files of: david3684/flm, Ugness/self-conditioned-fmlm, kvfrans/shortcut-models, gnobitab/RectifiedFlow, lafa-gh/large-flow-lms, and sophtang/Awesome-Continuous-Language-Models (used for discovery and dates).
- DNS-blocked hosts (each tried once): proceedings.mlr.press, one-step-lm.github.io, proceedings.iclr.cc, proceedings.neurips.cc, par.nsf.gov, jmlr.org. Because of these blocks, no FULL/PARTIAL reads were possible. The JMLR version of stochastic interpolants (v26, 23-1605) exists but could not be fetched.
- I did not try arxiv.org, huggingface.co or openreview.net (blocked per the brief).
- Every seed was verified. The suspicious 2610.42018 resolves to "Asynchronous Flow Map Language Models" in search, scirate and the Awesome-list README. 2610.37115 (SERF) is CITED-ONLY.
- Leads not followed (all from the Awesome list): ELF-REG 2609.29102, ConvergeFlow 2608.23551, BCT 2610.27641, EFlows 2607.21585, FlowLM 2605.20199, Coupling Models 2605.07193, Verifier Backprop 2610.19080, ChainFlow 2611.08669, Dirichlet FM 2402.05841, and Language Rectified Flow 2403.16995.
