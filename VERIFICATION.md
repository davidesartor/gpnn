# Verification of REVIEW.md and CORE_IDEAS.md

Date: 2026-12-01. Verifier: independent spot-check agent. REVIEW.md and CORE_IDEAS.md were not edited.

## Method

1. **Trace.** For each sampled claim I located the number in `notes/<id>.md` (and, where needed, `clusters/*.md`) and compared its value, its direction, any hedge ("up to", "~"), the baseline, the matching type and the provenance tag (`[abs]`, `[README]`, `[2nd]`, `[FULL]`).
2. **Re-verify against the primary source.** Every `[README]`-tagged number in the sample was re-checked this session. I downloaded the official README (or the project-page source) with `curl` from raw.githubusercontent.com and grepped for the number, so the match is verbatim and does not depend on WebFetch's summariser. Sources fetched:
   - `Ugness/self-conditioned-fmlm`, `amazon-science/ALoDLM`, `kuleshov-group/mdlm`, `andreamiele/fp-mgm`, `locuslab/eqr`, `SamsungSAILMontreal/TinyRecursiveModels`, `raymin0223/mixture_of_recursions`, `david3684/flm`, `ML-GSAI/LLaDA`, `Ber666/reasoning-by-superposition`, `eigendash/loopmdm-mlx` (third-party), all as `README.md`;
   - `Ouro-LLM/ouro-llm.github.io/main/index.html` (the Ouro project page).

   For the one FULL item (`notes/liu2025-perfect-diffusion-tc0.md`), I compared REVIEW §2.4 against the note. The PDF was not re-fetched.
3. **Sources I could not reach.** `[abs]` and `[2nd]` claims cannot be re-checked: arXiv and the paper hosts are blocked, and the WebSearch budget is exhausted, so I did not attempt it. Those claims get at best CONSISTENT-WITH-NOTE.
4. **Verdicts.**
   - **V** (VERIFIED-SOURCE): seen verbatim in the primary source this session.
   - **C** (CONSISTENT-WITH-NOTE): matches the note; the primary source is not re-checkable.
   - **M** (MISMATCH): differs from the note. The correction is given in the table.
   - **U** (UNTRACEABLE): no note contains the claim (it appears only in a cluster summary, or nowhere).

## Results table

### §4 controlled-comparison table (all 34 rows)

| # | Claim (abridged) | Note | Verdict | Correction / comment |
|---|---|---|---|---|
| 1 | Nie: ~16× compute gap, train FLOPs | 2410.18514 | C | |
| 2 | Sahoo: +12% FLOP efficiency (CE objective) | 2602.15014 | C | Note: "~12% more FLOPs-efficient" |
| 3 | von Rütte: similar loss when compute-bound; uniform prefers params | 2512.10858 | C | |
| 4 | Prabhudesai / Ni: diffusion wins past critical compute; matched on train FLOPs + unique data | 2507.15857, 2511.03276 | M | Ni's note says matched on "params and unique data; FLOP basis not stated". The train-FLOP matching applies only to Prabhudesai. |
| 5 | DiffusionGemma MMLU-Pro 77.6 vs 82.6 | 2608.00146 | C | Source is an NVIDIA model card snippet, as tagged |
| 6 | MDLM vs SEDD 40.1 vs 127.1 s (T=5k), A5000, batch 1 | 2406.07524 | V | README: "64 samples on a single A5000 GPU with `batch_size=1`"; SEDD 127.1; MDLM+ddpm_cache 40.1 |
| 7 | Khalil & Kundu ~98.7% vs ~31% Pass@N | icml2026-khalil-inference-frontiers | C | |
| 8 | LoopMDM +8.5 GSM8K pts; up to 3.3× fewer train FLOPs | 2605.26106 | M | The note says "**Up to** +8.5 points". "Up to" was dropped. |
| 9 | Looped UDLM 2.8× / 3.3× fewer train FLOPs; gen-PPL up to 9.8% lower | 2610.30066 | M (minor) | The note says "up to 2.8× (OWT) and 3.3× (FineWeb-Edu)". "Up to" was dropped. |
| 10 | R-MDM Countdown-3 T=10: 92.4 vs 59.4; matching "ambiguous" | 2606.18022 | C | |
| 11 | CoFRe Gen PPL 830.8 → 375.6 → 101.8; params −38.8%; 96 block forward passes | 2605.31215 | V | README: "At a budget of 96 transformer-block forward passes, Gen. PPL improves from 830.8 (MDLM) to 375.6 (FP-MDLM) and to 101.8 (CoFRe)"; "reduces parameters by 38.8%" |
| 12 | ALoDLM 133.5 vs WeDLM 154.6 GFLOPs/token at 93.25% | 2610.04198 | V | README: "At the 93.25% accuracy threshold … 133.5 GFLOPs per generated token for ALoDLM versus 154.6 for WeDLM" |
| 13 | FMLM\* vs FMLM gPPL 113.91/93.66/73.86 vs 168.30/133.29/111.31 | 2607.00714 | V | README table rows for 1, 2 and 4 steps match exactly |
| 14 | Untied SC: LangFlow 8-step gPPL 531 → 62 | 2608.22244 | C | |
| 15 | FLM vs MDLM, Maze15 95% at 64 steps, 36.5% fewer params | 2610.09416 | C | |
| 16 | Saunshi k⊗L ≈ kL⊗1 ≫ k⊗1; ppl worse at iso-FLOP | 2502.17416 | C | |
| 17 | Iso-depth φ=0.46 (0.65 with hyperconnections); 410M r=4 ≈ 580M | 2604.21106 | C | |
| 18 | Parcae −6.3% val ppl vs prior looped models | 2604.12946 | M (minor) | The note says "**up to** 6.3% lower". "Up to" was dropped. |
| 19 | Closing the Loop: iso-param win; "approaches" 3.9B with 36% params | 2610.00673 | C | The 3.9B figure comes from an HF-page snippet (2nd), as tagged |
| 20 | Done Right I: sandwich MATH500 20.80 → 32.80 (730M, 336B tok) | 2610.23036 | C | |
| 21 | Done Right I: tie with the 112-layer FF MoE on MATH500; FF leads most others | 2610.23036 | C | |
| 22 | LoopMoE: 8/9 benchmarks, +>1 pt, 3B, persists at 9B | 2606.04438 | C | |
| 23 | UpLoop: 22.99 → 27.52 (22 tasks), 1.3B | 2610.41720 | C | |
| 24 | Loopies overtakes after ~600B tok; wall-clock matched (~1.42×, 2nd) | 2607.16051 | C | |
| 25 | Done Right II: matches full-cache average with 3× smaller KV | 2610.06833 | C | |
| 26 | Ouro 1 loop vs 4 loops: MMLU ~40% vs 67.35% | 2510.25741 | V | Project page: "Fixed depth: 1 loop ≈ 40%, 4 loops 67.35%." |
| 27 | 7M TRM vs 27M HRM: Sudoku 87.4 vs 55.0; Maze 85.3 vs 74.5 | 2510.04871 | M | The note says Sudoku 87.4% is **TRM-MLP, 5M**; the attention variant gets 74.7%. Maze 85.3 is TRM-Att. |
| 28 | ARC Prize: HRM vs similar-size transformer within ~5 pp | arcprize-hrm-analysis | C | |
| 29 | Looped Flows ARC-1 58.8 vs 44.6; ARC-2 12.2 vs 7.8 | 2609.11801 | C | |
| 30 | EqR vs equal-size TRM, Maze-Unique 98.6 vs 89.4 | 2605.21488 | V | README: "EqR reaches **98.6% peak exact accuracy**, while the equally sized TRM reaches **89.4%**" |
| 31 | FRM 98.7% at 44× fewer inference FLOPs vs EqR [abs+README] | 2606.29150 | U | Not in the FRM note, which is ABSTRACT with code "unverified". The claim appears only in clusters/A3-flow.md (tagged "abstract snippet") and clusters/C-recursive-reasoners.md (tagged "abstract + README"); the two disagree. The README tag is unsupported. |
| 32 | CMM 5M vs TRM 5M Sudoku 93.7 vs 87.4 | 2603.22871 | C | |
| 33 | PTRM 87.4 → 98.75 | 2605.19943 | C | |
| 34 | CGAR 86.02 vs 86.65 at 1.71× less training time | 2511.08653 | C | |

### §2 / §3 numeric claims (spread sample)

| ID | Claim | REVIEW loc. | Note | Verdict | Correction / comment |
|---|---|---|---|---|---|
| S1 | Nie ~16× gap | §2.1 L43 | 2410.18514 | C | |
| S2 | Sahoo ~12% | §2.1 L43 | 2602.15014 | C | |
| S3 | von Rütte up to 10B / 1e22 FLOPs | §2.1 L45 | 2512.10858 | C | |
| S4 | Duo better on GSM8K at 1.7B despite worse ppl | §2.1 L45 | 2602.15014 | C | |
| S5 | DiffusionGemma 77.6 vs 82.6 | §2.1 L46 | 2608.00146 | C | |
| S6 | Gemini Diffusion GPQA 40.4 vs 56.5 | §2.1 L46 | gemini-diffusion | C | |
| S7 | LoopMDM "+8.5 GSM8K points, params-matched" | §2.1 L47 | 2605.26106 | M | "Up to" was dropped |
| S8 | LoopMDM up to 3.3×; Looped UDLM 2.8× / 3.3× | §2.1 L48 | 2605.26106, 2610.30066 | M (minor) | "Up to" was dropped for Looped UDLM |
| S9 | Looped UDLM 26.0% / 34.8% fewer loops | §2.1 L49 | 2610.30066 | C | 26.0% is for uniform loop sampling, 34.8% for FLOP-proportional |
| S10 | Loopholing Countdown4 45% → 56.3% | §2.1 L50 | 2510.19304 | C | |
| S11 | FMLM\* vs FMLM gPPL triplets | §2.1 L51 | 2607.00714 | V | |
| S12 | Duo distillation 1024 → 8 NFE | §2.1 L55 | 2506.10892 | C | |
| S13 | 2609.33947: 16 steps beat 1024 | §2.1 L55 | 2609.33947 | C | |
| S14 | LLaDA README: best at steps = response length | §2.1 L56 | 2502.09992 | V | README: "LLaDA achieves optimal performance when the number of sampling steps equals the response length." |
| S15 | R-MDM Countdown-3 92.4% vs 59.4% | §2.1 L58 | 2606.18022 | C | |
| S16 | MLX reimplementation did not reproduce LoopMDM's quality gains | §2.1 L58 | 2605.26106 | V | eigendash/loopmdm-mlx README: "The experiment below *does not* reproduce the paper's qual[ity gains]"; 0.235 vs 0.081 |
| S17 | FRM self-conditioning 13.1% → 32.6% | §2.1 L59 | 2606.29150 | C | |
| S18 | 2610.09416 Maze15 95% at 64 steps, 36.5% fewer params | §2.1 L60 | 2610.09416 | C | |
| S19 | Mercury 1109, Seed 2,146, Gemini ~1479 tok/s | §2.1 L63 | 2506.17298, 2508.02193, gemini-diffusion | C | |
| S20 | ALoDLM 65.5 vs 63.8; 80.3 vs 78.5 (11-benchmark mean) | §2.1 L64 | 2610.04198 | V | README Table 1 and "unweighted mean of eleven benchmark[s]" |
| S21 | ALoDLM 133.5 vs 154.6 GFLOPs/token | §2.1 L64 | 2610.04198 | V | |
| S22 | FMLM 32-step 45.09 beats its 1024-step teacher 62.23 | §2.1 L66 | 2602.16813 | V | david3684/flm README: 1024 steps 62.23; 32 steps 45.09 |
| S23 | DFM-ESD 1-step gPPL 5.33 at entropy 0.26 | §2.1 L66 | 2607.00714 | V | README 1-step rows: gPPL 5.33, entropy 0.26 |
| S24 | Parcae "−6.3% val ppl, params and data matched", listed as a looped-vs-non-looped-twin win | §2.2 L71 | 2604.12946 | M | Two problems. "Up to" was dropped. Wrong baseline: the 6.3% is vs **prior large-scale looped models**, not non-looped twins. The param/data matching refers to the RDM-vs-Transformer comparison. |
| S25 | φ=0.46 / 0.65; 410M ≈ 580M at 1B training cost | §2.2 L73 | 2604.21106 | C | |
| S26 | Closing the Loop "approaches" 3.9B with 36% params [2nd] | §2.2 L74 | 2610.00673 | C | |
| S27 | No Free Loop: post-hoc loops pay off only for small models | §2.2 L76 | 2610.42030 | C | |
| S28 | LoopMoE 8/9, +>1 pt, 3B / 9B | §2.2 L79 | 2606.04438 | C | |
| S29 | UpLoop 22.99 → 27.52, training FLOPs matched | §2.2 L79 | 2610.41720 | C | |
| S30 | Ouro 6-benchmark avg 72.39 → 69.87 (1.4B), 77.44 → 76.44 (2.6B), T=4 → T=8 | §2.2 L80 | 2510.25741 | V | Project page "by recurrent step" tables: Average at T=4 / T=8 = 72.39 / 69.87 and 77.44 / 76.44; 6 benchmarks |
| S31 | STARS 74.18 → 65.55, 100% arithmetic | §2.2 L80 | 2605.26733 | C | The note's provenance is "PDF snippets"; REVIEW's [abs] is acceptable |
| S32 | >100 unseen recurrences stable | §2.2 L86 | 2604.11791 | C | |
| S33 | Ouro-1.4B MMLU 67.35 vs Qwen3-4B 73.19; Ouro-2.6B MMLU 74.60 vs 76.63, GSM8K 81.58 vs 83.09 | §2.2 L89 | 2510.25741 | V | Project page tables match exactly |
| S34 | Loopies ~1.42× block work [2nd] | §2.2 L90 | 2607.16051 | C | |
| S35 | ARC Prize: within ~5 pp; 35.7 → 39.0; ~19 → 39 | §2.3 L97 | arcprize-hrm-analysis | C | |
| S36 | TRM (7M) vs HRM: Sudoku 87.4 vs 55.0, Maze 85.3 vs 74.5, ARC-1 ~45 vs ~40, ARC-2 8 vs 5 | §2.3 L99 | 2510.04871, 2506.21734 | M | Same issue as row 27: the Sudoku 87.4 is the 5M MLP-T variant |
| S37 | 2512.11847: zero without puzzle ID; ~11 pp from voting | §2.3 L100 | 2512.11847 | C | |
| S38 | HRM ~41% → 32% ARC-1, 2% ARC-2 | §2.3 L101 | arcprize-hrm-analysis | C | |
| S39 | TRM README ARC-AGI-2 / ARC-AGI-1 leakage warning | §2.3 L101 | 2510.04871 | V | README: "ARC-AGI-2 training data contains some ARC-AGI-1 eval data" |
| S40 | Aug. HRM 54.5 → 96.9; PTRM 87.4 → 98.75; EqR >99 (breadth 128); GRAM 97.0; Energy 98.97 (K=128) | §2.3 L103–107 | 2601.10679, 2605.19943, 2605.21488, 2605.19376, 2607.10128 | C | |
| S41 | Looped Flows Sudoku 97.9 | §2.3 L108 | 2609.11801 | U | Only in clusters/C-recursive-reasoners.md; not in the note |
| S42 | FRM 98.7% at 44× fewer FLOPs [abs + README] | §2.3 L110 | 2606.29150 | U | Same as row 31 |
| S43 | Looped Flows 74.5 → 97.9 from 8 to 128 steps [abs] | §2.3 L113 | 2609.11801 | U | Only in clusters/C-recursive-reasoners.md L60; not in the note |
| S44 | Looped Flows 58.8 / 12.2 vs TRM 44.6 / 7.8; GRAM 52.0 / 11.1; DRM ~50.5 vs 45.7 | §2.3 L114 | 2609.11801, 2605.19376, 2604.18839 | C | |
| S45 | Liu [FULL]: exact-score TC0 net → non-uniform TC0; T = O(d²) independent of n since ε_score = 0; non-score smooth field is Turing-complete; discrete conjecture | §2.4 L133–140 | liu2025-perfect-diffusion-tc0 | C | Faithful. Wording nit: the note says the network computes the exact score "of some initial distribution ρ0" (i.e. of its forward process); "of a noised distribution" is an acceptable paraphrase. |
| S46 | Svete & Sabharwal: log N steps → regular languages; constant steps → AC0 | §2.4 L140 | 2510.13117 | C | |
| S47 | Exchange rate O(s/L), O(t·s^{1/k}/L) | §2.4 L130 | 2610.25998 | C | |
| S48 | MoR "up to 2× greater inference throughput … at similar accuracy" | §2.5 L145 | 2507.10524 | V | README line 34, verbatim |
| S49 | Coconut theory: 2-layer, D steps vs O(n²) for discrete CoT | §2.5 L147 | 2505.12514 | V | README: "two-layer transformer with D steps of continuous CoTs … requires O(n²) decoding steps" |
| S50 | Done Right I injection costs ~3.6 MATH500 [2nd] | §3 L163 | 2610.23036 | C | |
| S51 | Header evidence counts (155 notes; 1 FULL; ~35 A+R; ~100 ABSTRACT; ~18 CITED/UNVERIFIED) | header L3–9 | all notes | C | Actual: 155; 1; 34; 102; 18 |
| S52 | "Diffusion overtakes AR … Matching: training FLOPs plus unique tokens" (both papers) | §2.1 L44 | 2511.03276 | M | Same as row 4 |

### Non-numeric consistency observations (not counted in the totals)

- **§4 pattern line (L218)** lists row 8 among the rows that match inference FLOPs, but row 8's Matching column says "params; train FLOPs". The only inference-matched LoopMDM claim in the note is the unquantified "outperforms non-looped deeper MDMs with comparable per-step compute".
- **§2.5 (L145)** puts DeeBERT under the KV-cache problem, but notes/deebert-acl2020.md says DeeBERT is encoder-only with "no KV-cache issue". The two-bottleneck framing comes from the MoR README, which cites CALM (notes/2207.07061.md).
- **Unknown ID:** 2510.04071 (§2.1 L44) has no note of its own. It is traceable only as a snippet-level mention inside notes/2507.15857.md and notes/2511.03276.md. Acceptable, because REVIEW labels it "snippet only".

## CORE_IDEAS.md check

All 41 arXiv IDs cited in CORE_IDEAS.md exist in `notes/`, and so do the slug items: the ARC Prize HRM analysis and Liu's FULL note. Support by idea:

| Idea | IDs exist | Supported by notes? | Comment |
|---|---|---|---|
| 1 Depth as a dial | yes | yes | |
| 2 Looping saves memory, not FLOPs | yes | yes | "Roughly half a unique layer" is a reviewer reading of φ=0.46 (an exponent). REVIEW's "less than half" is the safer phrasing. |
| 3 Ask what was matched | yes | yes | |
| 4 Depth must grow with n; polylog + padding → NC | yes | yes | |
| 5 Loops vs CoT | yes | yes | |
| 6 Deep supervision, not hierarchy | yes | yes | |
| 7 Noise + many tries unsticks recursion | yes | partly | "FRM … the only one that reports FLOPs": the 44× FLOP figure is not in notes/2606.29150.md (cluster summaries only) |
| 8 Loop inside the denoising step | yes | **mismatch** | "Halting adaptively removes a third or more of the loops": the notes give 26.0% / 34.8% (Looped UDLM). LoopMDM's 12 → ~5 is a secondhand third-party description. |
| 9 Carry memory between steps | yes | yes | |
| 10 Exact score ⇒ no serial power | yes | yes (FULL) | |
| 11 Convergence of within- and across-step recurrence | yes | yes (inferred, reviewer) | |
| 12 Few steps for fluency, not correctness | yes | yes | |
| 13 Data-efficient, compute-hungry | yes | yes | "Still trail their AR parent" rests on one model (DiffusionGemma) |
| 14 Looping past trained depth not free | yes | yes | |
| 15 Early exit vs cache | yes | yes | CALM and PonderNet are CITED-ONLY; the KV argument comes from the MoR README |

## Totals

| Verdict | §4 rows | §2/§3 claims | Total |
|---|---|---|---|
| VERIFIED-SOURCE | 6 | 12 | **18** |
| CONSISTENT-WITH-NOTE | 22 | 32 | **54** |
| MISMATCH | 5 | 5 | **10** |
| UNTRACEABLE | 1 | 3 | **4** |
| **Checked** | 34 | 52 | **86** |

Every MISMATCH is paraphrase drift: a dropped "up to", a wrong baseline (Parcae), a matching type over-extended (Ni et al.) or a model variant conflated (TRM 5M vs 7M). No sign or magnitude is wrong. All 4 UNTRACEABLE items (FRM 44×, and Looped Flows Sudoku 97.9 and 74.5 → 97.9) exist only in cluster summaries, not in the per-paper notes.

**Coverage:** I estimate ~125 numeric claims in REVIEW.md: ~34 table rows, ~80 distinct numeric statements in §2/§3, and ~10 in the header and §1. I checked **86, ≈ 69%**. All 34 rows of §4 were checked, and every `[README]` claim in §2 was re-verified at the source.

## Required corrections

REVIEW.md (exact old → new):

1. L47: `LoopMDM (+8.5 GSM8K points, params-matched) [abs]` → `LoopMDM (up to +8.5 GSM8K points, params-matched) [abs]`
2. L48: `Looped UDLM 2.8× (OWT) / 3.3× (FineWeb-Edu) [abs]` → `Looped UDLM up to 2.8× (OWT) / 3.3× (FineWeb-Edu) [abs]`
3. L44: `(2507.15857, 2511.03276) [abs]. Matching: training FLOPs plus unique tokens.` → `(2507.15857, 2511.03276) [abs]. Matching: training FLOPs plus unique tokens (2507.15857); params plus unique data, FLOP basis not stated (2511.03276).`
4. L71: `Parcae (−6.3% val ppl, params and data matched [abs])` → `Parcae (parameter- and data-matched vs Transformers [abs]; separately, up to 6.3% lower val ppl than prior large-scale looped models [abs])`
5. L99: `TRM's simplification (7M, 2 layers) beats HRM (27M): Sudoku-Extreme 87.4 vs 55.0` → `TRM's simplification (7M, 2 layers; the Sudoku figure is the 5M MLP-T variant, attention variant 74.7) beats HRM (27M): Sudoku-Extreme 87.4 vs 55.0`
6. L108: `  - Looped Flows 97.9` → `  - Looped Flows 97.9 (cluster-C summary only; not in notes/2609.11801.md)`
7. L110: `at 44× fewer inference FLOPs [abs + README].` → `at 44× fewer inference FLOPs [abs; recorded only in cluster summaries, not in notes/2606.29150.md].`
8. L113: `Looped Flows goes 74.5 → 97.9 from 8 to 128 steps [abs]` → `Looped Flows goes 74.5 → 97.9 from 8 to 128 steps [abs, per cluster-C summary; not in the paper note]`
9. Row 4: `| train FLOPs + unique data | abs |` → `| train FLOPs + unique data (Prabhudesai); params + unique data, FLOPs not stated (Ni) | abs |`
10. Row 8: `| +8.5 GSM8K pts; same NLL` → `| up to +8.5 GSM8K pts; same NLL`
11. Row 9: `| 2.8× / 3.3× fewer train FLOPs to NLL` → `| up to 2.8× / 3.3× fewer train FLOPs to NLL`
12. Row 18: `| −6.3% val ppl |` → `| up to −6.3% val ppl |`
13. Row 27: `| 7M TRM vs 27M HRM |` → `| TRM (7M; 5M MLP-T on Sudoku) vs 27M HRM |`
14. Row 31: `| inference FLOPs | abs+README |` → `| inference FLOPs | abs (cluster summaries only; FRM note lacks it) |`
15. L218: `mostly 8, 12, 17, 19, 21, 22 and 31.` → `mostly 12, 17, 19, 21, 22 and 31 (plus row 8 only via LoopMDM's unquantified "comparable per-step compute" claim).`
16. L145: `(CALM, DeeBERT) hits two systems problems` → `(CALM; DeeBERT is encoder-only) hits two systems problems in autoregressive decoding`

CORE_IDEAS.md:

17. `Halting adaptively removes a third or more of the loops.` → `Halting adaptively removes roughly a quarter to a third of the loops (26–35% in Looped UDLM).`
18. `FRM (2606.29150, the only one that reports FLOPs)` → `FRM (2606.29150, the only one that reports FLOPs; that figure is in the cluster summaries, not the FRM note)`

Optional alternative to items 6–8, 14 and 18: add the FRM 44× / 98.7% and Looped Flows Sudoku numbers, with their snippet provenance, to `notes/2606.29150.md` and `notes/2609.11801.md`, which would make them traceable. This should happen only if the cluster agent actually saw those snippets.
