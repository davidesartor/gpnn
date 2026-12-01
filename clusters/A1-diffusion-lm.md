# Cluster A1: discrete diffusion language models

Scope: masked vs uniform discrete diffusion, scaling, block/semi-AR diffusion, commercial dLLMs, serial-compute and reasoning limits.
Access: no paper full text was readable in this session (arXiv blocked; proceedings.mlr.press and proceedings.neurips.cc not resolvable). Everything here comes from search snippets of abstracts and from official GitHub READMEs. No note is FULL or PARTIAL.

## Papers handled

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 2310.16834 | SEDD | ABSTRACT+README | yes (seed) | Score-entropy discrete diffusion; GPT-2-competitive perplexity; 32x fewer NFEs for similar gen quality vs un-annealed GPT-2 |
| 2406.07524 | MDLM | ABSTRACT+README | yes (seed) | Masked diffusion = weighted MLM losses; SOTA diffusion PPL; README sampling-time tables |
| 2502.09992 | LLaDA | ABSTRACT+README | yes (seed) | 8B masked dLLM from scratch, 2.3T tokens; "competitive with LLaMA3 8B"; best when steps = response length |
| 2503.09573 | Block diffusion (BD3-LM) | ABSTRACT+README | yes (seed) | AR over blocks, diffusion within; block size interpolates AR<->diffusion |
| 2508.15487 | Dream 7B | ABSTRACT+README | yes (seed) | Strongest open 7B dLLM (authors); no numbers seen |
| 2506.17298 | Mercury | ABSTRACT | yes (seed) | Commercial dLLM; 1109 / 737 tok/s on H100 (Artificial Analysis) |
| 2512.15745 | LLaDA2.0 | ABSTRACT+README | yes (seed) | AR-to-diffusion conversion to 16B/100B MoE with a block-level WSD schedule |
| 2602.15014 | Scaling Beyond Masked Diffusion | ABSTRACT+README | yes (seed) | Iso-FLOP scaling of Duo/Eso-LM/MDLM/AR; uniform beats AR and MDLM on GSM8K at 1.7B despite worse PPL |
| 2512.10858 | Scaling Behavior of DLMs (von Rütte) | ABSTRACT | yes (seed; the seed list gave no name) | Noise types converge when compute-bound; uniform wants more params, less data; 10B / 1e22 FLOPs |
| 2602.21185 | Duo II / Duo++ | ABSTRACT+README | yes (seed) | Psi-samplers keep improving with more steps; curriculum -25% time, -33% memory |
| 2608.00146 | DiffusionGemma | ABSTRACT | yes (seed) | Uniform-state diffusion fine-tune of Gemma 4 26B-A4B; 256-token canvases; MMLU-Pro 77.6 vs 82.6 for the AR parent |
| 2506.10892 | Duo | ABSTRACT+README | yes | Uniform diffusion from Gaussian via argmax; DCD cuts NFE from 1024 to 8 |
| 2406.04329 | MD4 | ABSTRACT | yes | Simplified masked-diffusion ELBO; generalized state-dependent masking |
| 2211.15089 | CDCD | ABSTRACT | yes | Continuous diffusion on embeddings; score interpolation, time warping, self-conditioning |
| 2604.26985 | SCMDM | ABSTRACT | yes | Self-conditioning adaptation for masked diffusion with no extra NFEs |
| 2410.18514 | Scaling MDMs on text (Nie) | ABSTRACT | yes | MDMs need ~16x the compute of AR for equal loss |
| 2507.15857 | Diffusion beats AR (data-constrained) | ABSTRACT | yes | Diffusion overtakes AR past a critical compute point when data is repeated |
| 2511.03276 | DLMs are super data learners | ABSTRACT | yes | Crossover over AR when unique data is scarce |
| 2510.06303 | SDAR | ABSTRACT+README | yes | AR is much more compute-efficient; cheap AR-to-block-diffusion conversion |
| 2506.01928 | Eso-LMs | ABSTRACT | yes | AR/MDM hybrid with causal attention, KV cache, 14-65x faster than MDMs |
| 2502.09622 | Theoretical benefit and limitation of DLM | ABSTRACT | yes | Low SER needs steps at least linear in length (worst case) |
| 2510.13117 | Reasoning abilities of MDMs | ABSTRACT | yes | MDM = padded looped TF; constant steps = AC0; log N steps give regular languages |
| 2507.12549 | Serial Scaling Hypothesis | ABSTRACT (addendum appended; primary note from cluster C) | yes | Diffusion with a TC0 backbone stays in TC0 however many steps it takes |
| 2512.25014 | DLMs are optimal parallel samplers | ABSTRACT (addendum appended; primary note from cluster A2) | yes | With CoT, optimal sequential steps; revision/remasking strictly more expressive |
| 2602.23225 | Why DLMs struggle with truly parallel decoding | ABSTRACT | yes | Fast DLMs fall back to AR-like order |
| 2502.06768 | Train for the worst, plan for the best | ABSTRACT | yes | Adaptive unmasking order: Sudoku <7% to ~90% |
| 2609.33947 | Simple DLMs are better few-step generators | ABSTRACT | yes | A better sampler at 16 steps beats the standard sampler at 1024 |
| 2603.22075 | AR vs MDLM controlled comparison | ABSTRACT | yes | Tiny-scale study; AR overfits first, MDLM more diverse; param confound |
| icml2026-khalil-inference-frontiers | Inference-compute frontiers AR vs diffusion | ABSTRACT | ICML listing only, no arXiv ID found | Constraint satisfaction at matched inference FLOPs: AR ~31%, diffusion ~98.7% |
| 2508.02193 | Seed Diffusion Preview | ABSTRACT | yes | 2,146 tok/s on H20; edit-based training |
| gemini-diffusion | Gemini Diffusion | ABSTRACT (model page via snippet) | yes (no paper) | ~Flash-Lite parity on code; big gaps on GPQA and Global MMLU |
| 2607.05722 | Nemotron-Labs-Diffusion | CITED-ONLY | yes | Tri-mode AR/diffusion/self-speculation |

No seed went unverified. 2512.10858 (unnamed in the seed list) turned out to be von Rütte et al., "Scaling Behavior of Discrete Diffusion Language Models".

## What's established / contested / hype

All of the following is based only on abstracts and READMEs, so the evidence strength is at most "moderate (abstract-level)".

**Established, moderate evidence**
- Masked diffusion has a simple MLM-like ELBO (MDLM, MD4).
- On loss, compute-bound training of masked diffusion is less efficient than AR. Nie et al. report a constant ~16x compute gap at matched training FLOPs. SDAR says the same without numbers. Sahoo et al. 2026 recover ~12% with a cross-entropy objective, which still leaves a large gap.
- Under data repetition, diffusion overtakes AR past a critical compute point. Prabhudesai et al. and Ni et al. agree on this. A counterpoint (2510.04071, snippet only) is that token dropout explains most of the effect and that a regularized AR model behaves similarly.
- The large dLLMs that are competitive with AR were mostly converted from AR checkpoints rather than pretrained as diffusion: LLaDA2.0, SDAR, DiffusionGemma, and Dream per memory only. LLaDA 8B is the main from-scratch exception, and it is compared on parameters, not on tokens or FLOPs.
- Uniform-state vs masked diffusion. Von Rütte et al. find no clear loss advantage either way at compute-bound scale, with uniform diffusion favouring more parameters and less data. Sahoo et al. report that uniform diffusion is better on GSM8K at 1.7B despite worse perplexity. Both conclude that perplexity is a poor yardstick across families.

**Contested**
- Whether uniform beats masked. The Duo II README says "Uniform-state beats Masked diffusion", but von Rütte et al. find no clear advantage in loss. The matching basis behind the Duo II claim was not visible.
- How many steps are needed.
  - Pro few steps: DCD takes Duo from 1024 to 8 NFE. 2609.33947 gets better generative perplexity at 16 steps than the standard sampler at 1024. DiffusionGemma uses ~12 passes per 256-token block.
  - Contra, for reasoning: LLaDA's README says it is best at steps = length. Feng et al. prove a worst-case SER bound that is at least linear in length. 2602.23225 finds fast DLMs revert to AR-like order.
  - Reviewer reading: few steps suffice for fluency (TER, generative perplexity), but error-free reasoning chains need many sequential steps.
- Serial-compute theory.
  - Serial Scaling Hypothesis: continuous diffusion with a TC0 backbone stays in TC0 however many steps it takes.
  - Svete & Sabharwal: discrete MDMs with log N steps recognize regular languages, MDMs are equivalent to padded looped transformers, and constant steps give AC0.
  - Jiang et al.: optimal parallel sampling with CoT, and revision is strictly more expressive.
  - These results use different model classes, so they are not direct contradictions. The common thread is that serial power has to come from the number of committed discrete steps (or carried state), not from refining a continuous score. Svete & Sabharwal flag the discrete text between steps as an information bottleneck.

**Hype / weakly supported**
- Commercial speed claims: Mercury 1109 tok/s, Seed 2,146 tok/s, Gemini Diffusion 1479 tok/s, DiffusionGemma ~1,500 (or ~1,250) tok/s, LLaDA2.0-CAP 535 tok/s. These are throughput at low batch on differing hardware, with undisclosed model sizes and no FLOP matching. Where a quality comparison is reported against a same-size or same-tier AR model, the diffusion model is behind:
  - DiffusionGemma vs its AR parent: −5.0 MMLU-Pro.
  - Gemini Diffusion vs Flash-Lite: −16.1 GPQA, −9.9 Global MMLU, roughly level on code.

## Controlled comparisons found (diffusion vs a matched baseline)

| Paper | Comparison | Numbers | Matching | Provenance |
|---|---|---|---|---|
| Nie et al. 2410.18514 | MDM vs ARM loss scaling | 16x compute gap; with 16x compute MDM matches ARM and samples 1.4x faster with KV cache | training FLOPs | abstract snippet |
| Sahoo et al. 2602.15014 | Duo / Eso-LM / MDLM vs AR | MDM +12% FLOP efficiency with CE objective; at 1.7B Duo > AR and MDLM on GSM8K (no numbers seen) | iso-FLOP for scaling; params (1.7B) for GSM8K; GSM8K FLOP match not confirmed | abstract snippet; README budgets 6-100e18 FLOPs |
| von Rütte et al. 2512.10858 | masked vs uniform vs hybrid | similar loss when compute-bound; uniform: more params, less data; 10B / 1e22 FLOPs | training FLOPs | abstract snippet |
| Prabhudesai et al. 2507.15857 | MDM vs AR, repeated data | diffusion wins past a critical compute (power law in unique tokens) | training FLOPs + unique data | abstract snippet |
| Ni et al. 2511.03276 | DLM vs AR | 1.7B DLM on 10B unique Python tokens overtakes matched AR; 1B DLM >56% HellaSwag, >33% MMLU with 1B tokens | params + unique data; FLOPs not stated | abstract snippet |
| SEDD 2310.16834 | SEDD vs GPT-2 | PPL within +10% (v1) / outperforming (v3); same gen quality with 32x fewer NFEs vs un-annealed GPT-2 | params ("similarly sized"); NFE | abstract snippet |
| LLaDA 2502.09992 | vs LLaMA3 8B | "competitive" in ICL | params only; LLaDA 2.3T tokens, token match not stated | abstract snippet |
| MDLM 2406.07524 | vs SEDD sampling | 40.1 vs 127.1 s (T=5k); 60.4 vs 229.3 s (T=10k) | equal steps T, wall-clock, A5000, batch 1 | README table |
| Duo 2506.10892 | vs AR zero-shot PPL | better on 3 of 7 benchmarks; DCD 1024 to 8 NFE | not stated; NFE | abstract snippet |
| DiffusionGemma 2608.00146 | vs Gemma 4 26B-A4B (its AR parent) | MMLU-Pro 77.6 vs 82.6 | same base and params; inference FLOPs not stated | NVIDIA model card snippet |
| SDAR 2510.06303 | SDAR vs AR counterpart | 30B-A3B-Sci beats AR on GPQA and ChemBench; 1.7B on par with Qwen3-1.7B-AR-SFT (numbers only in README images) | same base and SFT data (params) | README text |
| LLaDA2.0-flash | vs Qwen3-30B-A3B-Instruct-2507 | 79.32 vs 79.47 average | roughly active-param tier | HF card snippet |
| Khalil & Kundu (ICML 2026) | Dream/LLaDA vs Qwen2.5 | constraint satisfaction Pass@N: ~98.7% vs ~31% plateau | inference FLOPs per candidate | ICML abstract snippet |
| Kim et al. 2502.06768 | MDM adaptive order vs ARM | Sudoku <7% to ~90%; beats teacher-forced ARM | not stated | abstract snippet |
| Vicentino 2603.22075 | MDLM vs AR on TinyStories | MDLM +4.7% wall-clock; AR overfits by 14k steps | steps/data/hardware; MDLM has ~31.6% more params | snippet |
| Gemini Diffusion | vs Gemini 2.0 Flash-Lite | see note (GPQA 40.4 vs 56.5, etc.) | not stated | model page snippet |

None of these is matched on inference FLOPs for single-sample reasoning at scale. The closest is Khalil & Kundu (Pass@N).

## Conflicts and open questions
- Uniform vs masked: is the GSM8K advantage of uniform diffusion (2602.15014) robust to FLOP matching, and how does it square with von Rütte's "no clear advantage at scale"?
- Steps for reasoning. Is the SER linear-steps bound (2502.09622) tight in practice? 2602.23225 and the LLaDA README suggest it is, while DiffusionGemma's ~12 passes per 256 tokens suggests either the tasks are easy or quality is lost (the −5 MMLU-Pro gap).
- Theory: does the TC0 result for continuous diffusion (2507.12549) carry over to discrete masked or uniform diffusion? 2510.13117 says discrete steps do add power (log N steps → regular languages).
- AR conversion confound: most large-scale "dLLM ≈ AR" claims start from AR weights, so diffusion-native pretraining efficiency at scale is untested beyond LLaDA 8B and von Rütte's 10B uniform model (loss only).
- Carried state between steps: self-conditioning (CDCD, SCMDM) and 2510.13117's "text bottleneck" point toward latent state across steps. The looped-diffusion cluster (A2) is the natural follow-up.

## Access log
- arxiv.org, openreview.net, huggingface.co, api.semanticscholar.org: not tried (blocked per brief).
- proceedings.mlr.press (SEDD v235/lou24a): getaddrinfo ENOTFOUND, so not allowed.
- proceedings.neurips.cc (MDLM): getaddrinfo ENOTFOUND, so not allowed.
- After these two failures the tool error said to stop trying further sites. I therefore did not try proceedings.iclr.cc, aclanthology.org (SDAR is in Findings ACL 2026), ai.google.dev, deepmind.google, or github.io project pages. Those hosts may work if they are allowed in the network settings.
- github.com: works. READMEs fetched: louaaron/Score-Entropy-Discrete-Diffusion, kuleshov-group/mdlm, kuleshov-group/bd3lms, ML-GSAI/LLaDA, DreamLM/Dream, inclusionAI/LLaDA2.0, s-sahoo/scaling-dllms, s-sahoo/duo, JetAstra/SDAR. Most README result tables are images, so no numbers could be read from them.
- Concurrency note: notes 2507.12549 and 2512.25014 were (re)written by clusters C and A2 at the same time. I appended an A1 addendum instead of overwriting.
