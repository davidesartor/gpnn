# Cluster E: halting, adaptive depth, latent reasoning (light coverage)

Coverage date: 2026-12-01.

**Access summary.** The WebSearch budget was exhausted before this cluster started (it is shared by every agent in the turn), so every entry here rests on GitHub only:
- official READMEs, unofficial implementations, and the EIT-NLP/Awesome-Latent-CoT listing (used for titles and IDs);
- no abstracts were read for most papers.

Proceedings hosts (proceedings.neurips.cc, proceedings.mlr.press, aclanthology.org) are blocked, so no FULL reads.

## Papers handled

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 1603.08983 | ACT (Graves) | CITED-ONLY | ID confirmed via 3 third-party repos | halting with ponder cost; used by the Universal Transformer (third-party README) |
| 2107.05407 | PonderNet | CITED-ONLY (method from the labml annotated implementation) | ID confirmed | p_n = λ_n∏(1−λ_j); loss Σ p_n L_n + β·KL(p ‖ Geometric(λ_p)) |
| 2207.07061 | CALM (NeurIPS 2022) | CITED-ONLY + official README | yes | early exit of decoder layers based on calibrated confidence measures |
| 2404.02258 | Mixture-of-Depths | CITED-ONLY | ID confirmed (unofficial repos) | token routing that skips blocks (content from memory only) |
| deebert-acl2020 | DeeBERT (ACL 2020) | CITED-ONLY + official README | venue confirmed; arXiv ID not | dynamic early exiting for BERT |
| elbayad2020-depth-adaptive | Depth-Adaptive Transformer (ICLR 2020) | UNVERIFIED-ID | no | could not search |
| 2412.06769 | Coconut (COLM 2025) | CITED-ONLY + official README | yes | continuous thoughts; curriculum over stages; `c_thought` per step |
| 2505.12514 | Reasoning by Superposition (NeurIPS 2025) | ABSTRACT+README | yes | 2-layer TF with D continuous-thought steps solves graph reachability (parallel BFS frontiers in superposition) vs O(n²) discrete-CoT steps |
| 2511.21581 | Learning When to Stop (adaptive latent reasoning via RL) | CITED-ONLY + README | yes | Llama Latent-6 (+RL) models released |
| 2505.20674 | Pondering LM (continuous-space pondering at pretraining) | CITED-ONLY | listing | — |
| 2603.02023 | PonderLM-3 (token-wise pondering, differentiable masking) | CITED-ONLY | listing | — |
| 2603.01914 | AdaPonderLM (gated token-wise adaptive depth) | CITED-ONLY | listing | — |
| 2509.23365 | Emergence of Superposition (training dynamics of continuous CoT) | CITED-ONLY | listing | — |
| 2507.10524 | Mixture-of-Recursions (cluster B note) | cross-ref | — | README: router assigns per-token recursion depth; recursion-wise KV caching; "up to 2× greater inference throughput … at similar accuracy" (README; matching basis: "similar accuracy", throughput) |
| 1807.03819 | Universal Transformer (existing note) | cross-ref | — | uses ACT (third-party README) |

## What's established, contested, hype (from what I read; all weak evidence)

- **Established (README-level):** early exit over a fixed stack (CALM, DeeBERT) runs into two systems problems. The MoR README (whose authors include CALM authors) names them:
  - missing KV cache for exited tokens;
  - idle compute in batched inference.

  Weight-tied recursion plus routing (MoR) is presented as the fix. This is the main technical reason halting moved from early-exit stacks to looped/recursive models.
- **Established (theory, README):** continuous latent thought (Coconut) has a provable advantage on graph reachability. It needs D steps instead of the O(n²) of the best known discrete-CoT construction, because a latent vector can hold several search frontiers (2505.12514).
  - It still needs D *serial* steps. The gain is in parallel width per step, not fewer serial steps.
- **Halting template:** PonderNet's geometric-prior KL (method read via a third-party implementation) remains the template for learned halting. [Unverified here] The older draft reports exit-gate collapse to one loop in 2026 looped LMs; I did not re-check this.
- **Hype risk (reviewer):** most 2025–2026 "adaptive latent reasoning" titles (PonderLM-3, AdaPonderLM, Learning When to Stop) were seen only as titles. I cannot assess whether their gains are compute-matched.

## Controlled comparisons found

- MoR README: "up to 2× greater inference throughput compared to standard transformers at similar accuracy". Matching: accuracy-matched throughput; README only; model sizes not given in the excerpt read.
- No other numbers were accessible.

## Conflicts / open questions

- Sequence-axis latent thought (Coconut, which pays one forward pass per thought) vs depth-axis loops. Per-token serial cost differs, and the comparison is formalised in 2509.25239 (cluster D), which was read only at abstract level.
- Does learned halting survive at LM scale without collapse? Not assessable from accessible text.

## Access log

- WebSearch: budget exhausted before this cluster, so no abstracts.
- Worked: raw.githubusercontent.com and github.com.
  - Official READMEs: facebookresearch/coconut, castorini/DeeBERT, google-research/t5x (contrib/calm), Ber666/reasoning-by-superposition, apning/adaptive-latent-reasoning, raymin0223/mixture_of_recursions.
  - Unofficial: labmlai PonderNet, astramind-ai/kyegomez Mixture-of-Depths, DeNeutoy/act-tensorflow, andreamad8/Universal-Transformer-Pytorch.
  - Listing: EIT-NLP/Awesome-Latent-CoT.
- Blocked: aclanthology.org (403), proceedings.neurips.cc, proceedings.mlr.press (DNS), so no FULL reads of CALM, PonderNet or DeeBERT.
- Unverified: the Depth-Adaptive Transformer ID; the DeeBERT arXiv ID.
