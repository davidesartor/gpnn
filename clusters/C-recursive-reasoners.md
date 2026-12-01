# Cluster C: small recursive reasoners (HRM, TRM, critics, 2026 variants)

Scope: tiny (0.3–27M) weight-tied recursive models trained from scratch on about 1k examples for Sudoku-Extreme, Maze-Hard and ARC-AGI. This note covers their critiques and the 2026 flow, equilibrium and stochastic variants.

## Papers handled (23 notes)

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 2506.21734 | HRM | ABSTRACT+README | yes (ID + repo) | 27M H/L recurrent model, ACT, about 1k examples; ARC-1 40.3% (public eval) |
| arcprize-hrm-analysis | ARC Prize HRM analysis (blog) | ABSTRACT (snippets; host blocked) | yes (title/date) | Semi-private 32% / 2%; the hierarchy adds little; the gain comes from outer-loop refinement |
| 2510.00355 | Ge/Liao/Poggio HRM critique | ABSTRACT | yes (by title; ID search alone failed) | The hierarchy is not essential; one-step gradient ≈ latent consistency model |
| 2510.04871 | TRM | ABSTRACT+README | yes (ID + repo + configs) | 7M, 2 layers, y/z recursion; ARC-1 45%, ARC-2 8%, Sudoku 87.4, Maze 85.3 |
| 2512.11847 | TRM on ARC-1 analysis | ABSTRACT | yes | Zero accuracy without puzzle ID; voting adds about 11 pp; accuracy mostly reached at the first recursion step |
| 2601.10679 | HRM "reasoning or guessing" | ABSTRACT | yes | Fixed-point violations; Augmented HRM 54.5% → 96.9% Sudoku |
| 2603.22871 | CMM (dynamical systems HRM) | ABSTRACT | yes | Contraction mapping; 5M → 93.7% Sudoku; 0.26M → 85.4% |
| iclr26-trm-attractor-landscape | TRM attractor search (workshop) | ABSTRACT | partly (listing only) | SAE analysis: TRM searches attractors, it does not refine |
| 2511.08653 | CGAR | ABSTRACT | yes | Depth curriculum: 1.71× faster TRM training for −0.63 pp |
| 2511.02886 | TTA of TRM | ABSTRACT | yes | ARC Prize 2025 semi-private 6.67% with test-time fine-tuning |
| 2604.18839 | Denoising Recursion Models | ABSTRACT | yes | Corrupt-then-recurse curriculum; beats TRM on ARC at equal params |
| 2604.21999 | UT needs memory | ABSTRACT+README | yes (ID + repo) | Single-block UT+ACT needs ≥8 memory tokens; about 57% Sudoku |
| 2605.12466 | Attractor Models | ABSTRACT | yes | DEQ-style output refinement; 27M → Sudoku 91.4, Maze-Hard 93.1 |
| 2605.19376 | GRAM | ABSTRACT+README | yes (ID + official repo) | Stochastic TRM via amortised VI; Sudoku 97.0, ARC-1 52.0, ARC-2 11.1 (author post) |
| 2605.19943 | PTRM | ABSTRACT+README | yes (ID + repo) | Test-time noise, K rollouts, Q-head pick; Sudoku 87.4 → 98.75 |
| 2605.21488 | Equilibrium Reasoners | ABSTRACT+README | yes (ID + repo) | Attractor training, depth × breadth scaling; Sudoku >99%; Maze-Unique 98.6 vs TRM 89.4 |
| 2606.18206 | Fixed-Point Reasoners (FPRM) | ABSTRACT | yes | Pre-norm, residual scaling, fixed-point halting; beats 7M baselines |
| 2606.29150 | Flow Reasoning Models | ABSTRACT+README | yes (ID + repo, no code yet) | Self-conditioned flow + Fixed-Point Forcing; Sudoku 99.5; 44× fewer FLOPs than EqR |
| 2607.10128 | Energy-guided Recursive Model | ABSTRACT | yes | Hopfield-energy candidate selection; Sudoku 98.97 at D=64, K=128 |
| 2609.11801 | Looped Flows | ABSTRACT | yes | Recurrence trained as a stateful flow; ARC-1 58.8, ARC-2 12.2, Sudoku 97.9 |
| 2609.39967 | What limits recursive reasoners | ABSTRACT (one excerpt) | yes | Gains come from optimisation and stability, not params or steps; ACT budget barely helps ARC/Maze |
| 2610.09759 | Unrolled Flow Models | ABSTRACT | yes | Rollout-trained flow LM; reachability proof; ProsQA 97% |
| 2507.12549 | Serial Scaling Hypothesis | ABSTRACT | yes | Diffusion with a TC0 backbone has constant serial depth (included for the conflict) |

All 11 seed IDs were confirmed to exist. No seed is UNVERIFIED-ID. 2510.00355 could only be confirmed by searching its title and authors; the ID alone returned nothing.

## Hyperparameter grid (from configs/READMEs fetched this session unless marked)

| model | params | inner n (L_cycles) | outer T (H_cycles) | deep sup. N_sup | carried state | halting | aug | test-time |
|---|---|---|---|---|---|---|---|---|
| HRM | 27M | 2 (L_layers 4) | 2 (H_layers 4) | halt_max_steps 16 | z_H, z_L [MEMORY] | ACT Q-head, explore 0.1 | Sudoku 1k×1000; ARC aug-1000 (960 tasks: ARC + ConceptARC) | ARC: voting over augmentations [MEMORY detail] |
| TRM | 7M (5M MLP-T on Sudoku per snippets) | 6 Sudoku / 4 Maze, ARC | 3 | 16 | y, z (detached between sup. steps) | halt sigmoid only ("ACT continue loss disabled") | Sudoku 1k×1000; Maze 1k×8; ARC aug-1000 | ARC pass@2 with 1000-aug voting (about +11 pp per 2512.11847) |
| PTRM | TRM weights | same as TRM | same | same | same + Gaussian noise σ | Q-head selects best of K | as TRM | K rollouts (example K=100, σ=0.2) |
| GRAM | about 10M (author post) | 3 transitions/sup step (third-party fork) | – | 16 (fork) | stochastic latent | – | as TRM | N samples (1–1000; paper fig N=20) |
| EqR | "equally sized" to TRM | depth 16 default, 64 paper | – | – | latent with random init + Langevin noise 0.5 | fixed-point convergence top-k | Sudoku 1k×1000 | breadth 128 restarts |
| Looped Flows | 5M Sudoku / 7M other | flow steps 8–128 | – | local per-noise-level losses | stateful denoiser | – | (TRM codebase) | single trajectory for Sudoku 97.9 |
| FRM | not seen | NFE (Sudoku-Lite mean 900) | – | Fixed-Point Forcing | self-conditioning channel | re-noise stability / restarts | – | sequential restarts |

## What's established, contested, or hype (evidence strength in brackets)

**Established (moderate; several independent sources agree, but none read in full):**
- HRM's H/L hierarchy is not the active ingredient. Evidence: the ARC Prize ablation (a transformer of similar size is within about 5 pp; hierarchy 35.7 → 39.0 vs deep supervision about 19 → 39), Ge/Liao/Poggio, and TRM's simplification winning with 4× fewer params.
- Training-time deep supervision (outer-loop refinement with carried, detached state) is the main driver.
- On ARC the scores depend on transductive puzzle-ID embeddings and heavy augmentation voting. 2512.11847 reports zero accuracy without the puzzle ID and about +11 pp from 1000-sample voting.
- Public-eval numbers do not carry over to semi-private: HRM fell from 41% to 32% on ARC-1 and scored 2% on ARC-2. TTA-TRM reached 6.67% on semi-private ARC-2.

**Established (moderate): deterministic recursion gets stuck in bad fixed points, and test-time stochastic breadth fixes much of it on Sudoku.**
- Six separate groups show this: Augmented HRM 54.5 → 96.9; PTRM 87.4 → 98.75; EqR >99 with breadth 128; GRAM 97.0 with N samples; Energy-guided 98.97 with K=128; Looped Flows resolving about 91% of TRM failures.
- Caveat: almost none of them match inference FLOPs against TRM. FRM is the exception, claiming 44× fewer FLOPs than EqR for the same 98.7% peak.

**Contested:**
- Does recursion depth itself matter? 2512.11847 finds TRM's ARC accuracy is mostly reached at recursion step 1. 2609.39967 finds that ACT budget helps Sudoku/arithmetic but not Maze/ARC. By contrast, Looped Flows (Sudoku 74.5 → 97.9 from 8 to 128 steps) and EqR (40,000-layer-equivalent unrolling) show large depth scaling on Sudoku.
- Reviewer reading: depth scaling is real on Sudoku-like constraint propagation but unproven on ARC.
- Sudoku-Extreme is close to saturated (>99%). Further gains there are weak evidence.

**Hype risk:**
- Comparisons with frontier LLMs ("0%" on Sudoku/Maze, PTRM 91 vs 55 on Pencil Puzzle Bench) pit task-specific trained models against zero-shot general models.
- ARC-2 headline numbers (8 → 11.1 → 12.2%) are public-eval, paper-reported and transductive. The ARC Prize 2025 Kaggle top score of 24% on private ARC-2 came from different systems.

## Controlled comparisons found

| paper | comparison | numbers | matching | provenance |
|---|---|---|---|---|
| ARC Prize blog | HRM vs similarly sized transformer, ARC-1 | within about 5 pp | params (approx.) | search snippet |
| ARC Prize via TRM | deep supervision on/off; recursion vs single pass | about 19 → 39; 35.7 → 39.0 | same model | snippet quoting TRM |
| TRM | TRM (7M) vs HRM (27M) | Sudoku 87.4 vs 55.0; Maze 85.3 vs 74.5; ARC-1 about 45 vs 40; ARC-2 8 vs 5 | not matched (TRM smaller) | abstract + snippets |
| Looped Flows | vs same-architecture TRM | ARC-1 58.8 vs 44.6; ARC-2 12.2 vs 7.8 | stored params (same arch); FLOPs not stated | abstract / secondary snippet |
| EqR | vs equally sized TRM, Maze-Unique | 98.6 vs 89.4 (HRM 0%) | stored params; test-time compute not matched | README |
| EqR | default setting, Sudoku | 86.4 vs TRM 84.1 vs HRM 61.0 | as in paper Table 15 | snippet |
| FRM | vs EqR peak Sudoku-Extreme 98.7 | same accuracy at 44× fewer inference FLOPs | inference FLOPs | abstract + README |
| CMM | 5M CMM vs 5M TRM, Sudoku | 93.7 vs 87.4 | stored params | abstract snippet |
| PTRM | TRM vs TRM + K rollouts | 87.4 → 98.75 | same weights; inference not matched | abstract snippet |
| CGAR | curriculum vs fixed-depth TRM | 86.02 vs 86.65 at 1.71× less train time | train wall-clock / FLOPs | abstract snippet |
| DRM | vs TRM, ARC | "beats at the same parameter count" (50.5 vs 45.7, secondary, unverified) | stored params | snippet |
| Unrolled Flows | vs baselines with >3× params, Sudoku/Maze | numbers not seen | params | abstract |

## Conflicts and open questions

1. **Unrolled Flows (2610.09759) vs the Serial Scaling Hypothesis (2507.12549).**
   - SSH: diffusion with a TC0 backbone has constant serial depth.
   - Unrolled Flows: a two-layer-transformer flow solves reachability, with steps growing with distance.
   - SSH's stated assumptions are a fixed output dimension and a well-trained *score-matching* backbone. Unrolled Flows explicitly abandons per-time-point supervision and trains through latent rollouts, so the learned map is a stateful recurrence, not the optimal score.
   - My reading (inferred, unverified; neither proof was read): the two theorems cover different model classes and do not contradict each other formally. The same applies to Looped Flows and FRM, which carry state across steps.
2. **Depth vs breadth.** Is the 2026 Sudoku jump from 87% to 99% due to more serial depth (Looped Flows, EqR depth) or to more parallel samples with a selector (PTRM, GRAM, Energy-guided, EqR breadth)? No paper I saw separates the two at matched FLOPs.
3. **ARC transfer.** Only Looped Flows (58.8 / 12.2), GRAM (52.0 / 11.1, author post) and DRM report ARC gains over TRM. All use the TRM-style public-eval protocol with puzzle embeddings. None has semi-private verification.
4. **GRAM ARC-2 number.** Author post gives 11.1%; a Digg summary gives 44.6%, which is almost certainly a mix-up with TRM's ARC-1 score.
5. **FRM title.** The arXiv abs title reportedly differs from the NeurIPS/GitHub title.
6. **TRM leakage warning.** The TRM README says ARC-AGI-2 training data contains some ARC-AGI-1 evaluation data, so ARC-1 numbers from models trained on ARC-2 data are contaminated.

## Access log

- **WebSearch:** works; used throughout.
- **raw.githubusercontent.com / github.com:** works. Fetched the HRM README and two configs, the TRM README and two configs, and the READMEs for locuslab/eqr, amins01/ptrm, helblazer811/Flow-Reasoning-Models, ahn-ml/gram-release, souspilot/TinyRecursive1oML (third-party fork) and che-shr-cat/utm-jax.
- **arcprize.org:** ENOTFOUND (not allowed). The ARC Prize HRM blog is known only from snippets.
- **neurips.cc:** ENOTFOUND (not allowed). Stopped trying.
- **amins01.github.io:** ENOTFOUND (github.io project pages not allowed).
- **proceedings.mlr.press:** ENOTFOUND (not allowed).
- **Not tried, per the brief:** arxiv, openreview, HF, semantic scholar API.
- **Seeds that could not be verified:** none. Every seed abstract was read only through snippets, so no paper has FULL or PARTIAL status.
- **Possible file collision:** notes 2507.12549, 2609.11801, 2610.09759 and 2606.29150 may also be written by the theory or diffusion cluster agents. Check for overwrites.
