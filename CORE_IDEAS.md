# Core ideas, in plain language

Each idea is tied to 2–3 papers from the corpus. The evidence is abstract- or README-level unless marked; see the header of `REVIEW.md`.

1. **Depth can be a dial, not a constant.** Reuse one block K times, and the amount of computation per token becomes something you choose at training or test time instead of a fixed architecture fact.
   - Universal Transformers (1807.03819), Huginn (2502.05171), Ouro (2510.25741).

2. **Looping saves memory, not FLOPs.** A looped model beats a same-size (same stored parameters) model. Against a model that spends the same compute per token with unshared layers, it ties or loses. One recurrence is worth roughly half a unique layer.
   - Saunshi et al. (2502.17416), iso-depth scaling laws (2604.21106, φ=0.46), Closing the Loop (2610.00673).

3. **Always ask what was matched.** The same experiment can be a "win" (matched params), a "tie" (matched inference FLOPs) or "uncontrolled" (third-party baselines, different data). Many headline claims shrink once the matching is pinned down.
   - Ouro's "matches 12B" (2510.25741), Loopies' wall-clock matching (2607.16051), ALoDLM vs Qwen3 (2610.04198).

4. **Theory says depth must grow with the problem.** Constant-depth transformers are stuck in a small complexity class (TC0). Loops that grow like log n buy real power (regular languages, graph connectivity), and polylog loops with padding reach NC. Current LMs, however, are trained with K = 2–4.
   - Merrill & Sabharwal (2503.03961, 2505.18948), Zhou & Lu (2610.25998).

5. **Loops and chain-of-thought are not interchangeable.** Loops are good for deterministic parallel work. Chain-of-thought brings memory (the written tokens) and randomness (sampling), and loops with a compressed state lack both.
   - Xu & Sato (2509.25239), Zhang (2605.30757), Merrill & Sabharwal on CoT (2310.07923).

6. **What made HRM work was supervising each refinement step, not the hierarchy.** HRM's two-speed hierarchy can be dropped (TRM). What matters is running the model several times, supervising each pass and detaching between passes. On ARC, much of the score comes from puzzle-ID embeddings and augmentation voting.
   - TRM (2510.04871), ARC Prize HRM analysis, TRM-on-ARC analysis (2512.11847).

7. **Deterministic recursion gets stuck, and noise plus many tries unsticks it.** On Sudoku, a recursive solver often settles on a wrong fixed point. Adding noise and restarts, then choosing among the candidates, takes it from ~87% to ~99%. That usually costs much more inference compute, and it has been shown on Sudoku, not on ARC.
   - PTRM (2605.19943), Equilibrium Reasoners (2605.21488), FRM (2606.29150, the only one that reports FLOPs; that figure is in the cluster summaries, not the FRM note).

8. **A diffusion LM can loop inside each denoising step.** Instead of only taking more denoising steps, you can run the denoiser's middle layers several times per step. At the same parameter count this improves quality and saves training FLOPs at ~150M scale. Halting adaptively removes roughly a quarter to a third of the loops (26–35% in Looped UDLM).
   - LoopMDM (2605.26106), Looped UDLM (2610.30066), R-MDM (2606.18022).

9. **A diffusion LM can also carry a memory between steps.** Standard masked diffusion throws away its hidden state after every step and keeps only the tokens. Feeding the previous estimate or latent back in (self-conditioning) turns the denoising steps into a real serial computation. Doing that well at depth requires training on the model's own states.
   - Self-conditioning (2208.04202), Loopholing (2510.19304), Flow Reasoning Models (2606.29150).

10. **More denoising steps alone don't add serial reasoning power.** If the network computes the exact noise-removal direction (the score), sampling converges in a number of steps that doesn't grow with the problem, so the whole sampler is no more powerful than one pass. Networks that don't follow the score, such as stateful or rollout-trained ones, escape this limit. That is why "Serial Scaling Hypothesis" and "Unrolled Flow Models" don't actually contradict each other.
    - Serial Scaling Hypothesis (2507.12549), Liu's precursor paper [FULL], Unrolled Flow Models (2610.09759).

11. **Recurrence across steps and recurrence within a step are now converging.** Stateful denoisers with per-step losses (Looped Flows) look like TRM with a flow schedule, and TRM looks like a denoiser with carried state. The missing experiment is a FLOP-matched comparison of looping inside a step against carrying state across steps.
    - Thinking with Looped Flows (2609.11801), TRM (2510.04871), FMLM\* / fixed-point flows (2607.00714).

12. **Few steps suffice for fluency, but not necessarily for correctness.** Distilled flow and diffusion LMs write fluent text in 1–8 steps. Getting every token of a reasoning chain right seems to need roughly as many sequential steps as the answer is long. Generative perplexity hides this and can even rank a student above its own teacher.
    - Duo (2506.10892), Feng et al. (2502.09622), FMLM (2602.16813).

13. **Diffusion LMs are data-efficient but compute-hungry.** With unlimited fresh data, masked diffusion needs roughly 16× AR's compute for equal loss. When data must be repeated, diffusion eventually wins. Most strong large dLLMs are converted from AR checkpoints, and they still trail their AR parent at matched size.
    - Nie et al. (2410.18514), Prabhudesai et al. (2507.15857), DiffusionGemma (2608.00146).

14. **Looping past the trained depth is not free.** Looped LMs usually get worse when run for more loops than they were trained with. Methods that enforce stable fixed points fix this on synthetic arithmetic but not yet on LM math.
    - Ouro (2510.25741), STARS (2605.26733), mechanistic fixed points (2604.11791).

15. **Stop early only where you can keep the cache.** Early exit from a fixed stack breaks the KV cache and wastes batch slots. Routing tokens through a shared recursive block (Mixture-of-Recursions) is the systems-friendly version of adaptive depth.
    - CALM (2207.07061), Mixture-of-Recursions (2507.10524), PonderNet (2107.05407).
