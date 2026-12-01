# Cluster D: theory of looping vs CoT, memory limits, serial scaling, power of diffusion/parallel decoding

Coverage date: 2026-12-01.

**Access summary.**
- The WebSearch budget (shared by every agent in this turn) ran out partway through this cluster. All later evidence comes from GitHub only.
- Every proceedings host is blocked (see the access log at the end).
- One FULL read was possible: the precursor paper to the Serial Scaling Hypothesis, as an 8-page PDF in the author's GitHub blog repo.

## Papers handled

| id | short name | read_status | verified? | one line |
|---|---|---|---|---|
| 2503.03961 | Little Depth (Merrill & Sabharwal) | ABSTRACT | yes | Θ(log n)-depth uniform log-precision transformers recognize regular languages and solve graph connectivity |
| 2505.18948 | Padding (Merrill & Sabharwal) | ABSTRACT | yes | poly padding = TC0; adding O(log^d n) loops gives exactly FO-uniform TC^d, so NC overall |
| 2310.07923 | CoT expressivity (Merrill & Sabharwal) | ABSTRACT | yes | log-step CoT adds little (within L); linear steps reach regular languages (within CSL); poly steps = P |
| 2505.19245 | To CoT or To Loop (Xu & Sato) | ABSTRACT | yes (seed) | loops better for deterministic parallel work, CoT+sampling better for approximate inference; superseded |
| 2509.25239 | CoT vs Latent Thought (Xu & Sato, ICML 2026) | ABSTRACT | yes (seed) | latent thought parallelizes better; CoT gains approximate counting via stochasticity; log/polylog separations |
| 2605.30757 | Compressed loops memory separation (Zhang) | ABSTRACT | yes (seed) | compressed-state loops are capped by state size, so they can't decide P-complete problems that poly CoT can |
| 2610.25998 | Internalizing CoT into loops (Zhou & Lu) | ABSTRACT | yes (seed) | constant-bit looped TF simulating a TM with context O(s/L) and tokens O(t·s^{1/k}/L) |
| 2507.12549 | Serial Scaling Hypothesis (ICLR 2026) | ABSTRACT (+ addendum) | yes (seed) | TC0-backbone diffusion, even with infinite steps, solves only TC0 problems (w.h.p. version) |
| liu2025-perfect-diffusion-tc0 | Perfect diffusion is TC0, bad diffusion is Turing-complete | **FULL** | yes (PDF via GitHub) | exact-score ⇒ non-uniform TC0; a non-score smooth field ⇒ counter-machine / Turing-complete |
| 2607.13031 | Seriality Gap in video diffusion | ABSTRACT+README | yes (seed) | denoising steps add no serial compute beyond the backbone for deterministic video prediction; hard-sphere testbed |
| 2610.09759 | Unrolled Flow Models (cluster C note; addendum added) | ABSTRACT | yes | a 2-layer TF flow solves reachability with Euler steps growing with distance; rollout training |
| 2505.12514 | Reasoning by Superposition (in E) | ABSTRACT+README | yes | 2-layer TF with D continuous-thought steps solves reachability (vs O(n²) discrete CoT steps) |
| 2611.13594 | Transformers Provably Learn Graph Search / exponential power of depth | CITED-ONLY | title only | — |
| 2602.01148 | Capabilities and Fundamental Limits of Latent CoT | CITED-ONLY | title only | — |
| 2605.28600 | Transformers Provably Learn to Internalize CoT | CITED-ONLY | title only | — |
| 2505.23648 | CoT2: continuous CoT enables parallel exploration | CITED-ONLY | title only | — |
| 2502.17416 | Saunshi et al., Latent Thoughts (cluster B note) | cross-ref only | — | not re-read here |
| 2301.13196 | Giannou et al., Looped TF as Programmable Computers (cluster B note) | cross-ref; official README fetched | — | README: looped TF implements SUBLEQ; programs factorial, reverse_list, linear_search; README lists read-instr / read-mem / subtract / write / branch / error-correction blocks |
| 2510.13117, 2502.09622, 2512.25014 | diffusion-theory notes by clusters A1/A2 | cross-ref only (ABSTRACT there) | — | MDM ≡ padded looped TF; SER needs steps ≥ linear in L; DLMs are optimal parallel samplers |

## Theorem ledger: precise claims as far as accessible

- **Depth growing with n (2503.03961).**
  - Setup: uniform transformers with ~c·log n-bit precision and depth Θ(log n).
  - Result: regular languages and graph connectivity, both outside TC0 under conjectures.
  - Comparison: the abstract says depth scaling is "more efficient" than width or CoT scaling (exact bounds not seen).
  - Evidence: abstract-level; the theorem text was not read.
- **Padding + looping (2505.18948).**
  - Setup: averaging-hard attention with masked pre-norm.
  - Results: poly padding gives exactly FO-uniform TC0; poly padding with O(log^d n) loops gives exactly FO-uniform TC^d; together this reaches NC.
  - Evidence: abstract-level.
- **CoT (2310.07923).**
  - O(log n) steps give slight power, within L.
  - O(n) steps give all regular languages under (projected / generalized) pre-norm, and stay within context-sensitive languages.
  - poly(n) steps give exactly P.
  - Evidence: abstract-level.
- **CoT vs loops (2505.19245 → 2509.25239).**
  - Loops/latent thought win on parallelizable deterministic computation; CoT wins on approximate counting/sampling thanks to stochastic decoding.
  - The separations are in "logarithmic and polylogarithmic regimes".
  - Not seen: precision and loop-vs-length details.
- **Memory (2605.30757).** A compressed loop is bounded by its recurrent-state size, so it cannot decide P-complete problems that poly CoT can, "under a standard complexity assumption". The state bound and the assumption were not seen.
- **Exchange rate (2610.25998).**
  - Constant bit size, with the softmax variant also covered under the paper's finite-precision kernel.
  - The loop count L divides both context, O(s(n)/L), and generated tokens, O(t(n)s(n)^{1/k}/L), relative to the unlooped queue-machine simulation.
- **Diffusion (liu2025 FULL; 2507.12549 ABSTRACT).**
  - Assumptions: a TC0 family of score networks that is *exact* for some initial distribution with E‖x0‖ ≤ 1, in the infinite-time SMLD limit, with a constant-margin probability bound.
  - Conclusion: non-uniform TC0, via derandomization with an advice string.
  - Proof hinge: T = c·c'·d² steps suffice independent of n, because the [LY24] TV bound c·d(log T)³/T + c·ε_score·√log T has no n-dependence when ε_score = 0.
  - Converse: a smooth, Lipschitz-bounded, non-score field simulates counter machines. A space-f(n) TM needs e^{O(f(n))} steps.
  - ICLR version (snippets only) adds a "high probability" phrasing and "fixed intrinsic/output dimension", and reportedly treats "good" (not only perfect) scores.

## What's established, contested, hype (in this cluster, from what I read)

- **Established, at the level of abstracts from multiple papers by independent groups:**
  - With log-ish precision, constant depth/loops sits in TC0.
  - Depth or loops growing with n buy power that CoT gets only with more steps: log n loops reach regular languages and connectivity; polylog loops with padding reach NC.
  - Polynomial CoT reaches P.
- **Established nuance (abstract):** "loops ⊇ CoT" is not true in general.
  - Xu & Sato separate on stochastic sampling / approximate counting.
  - Zhang separates on memory when the loop carries a compressed state.
  - Rough synthesis: loops trade serial tokens for depth, while CoT supplies memory plus randomness.
- **Moderately supported (FULL read of one precursor paper):** "diffusion steps add no serial power" holds only for *exact-score* diffusion. The same author proves that unconstrained (non-score) iterative diffusion dynamics are Turing-complete.
  - Statements like "denoising steps add only constant serial compute" (older draft; snippets) are over-broad without this qualifier.
- **Contested or open:**
  - The approximate-score case. The authors conjecture TC0 holds; the ICLR version may prove something here (unread).
  - Discrete diffusion. Liu conjectures TC0 "regardless of score network quality" (PDF). Svete & Sabharwal [2510.13117, ABSTRACT] state that MDMs with log N steps recognize regular languages, which is outside TC0 under the usual conjecture. Jiang et al. [2512.25014, ABSTRACT] state that DLMs reach any depth-d circuit distribution in d rounds.
  - These are a conjecture vs theorems under different models: committed discrete tokens act as carried state between steps, and no exact-score requirement is imposed. So it is not a clean contradiction. reviewer inference.
- **Hype risk:** "loop count is a third scaling axis" framings rest on expressivity existence proofs (2503.03961, 2610.25998, 2610.09759's construction). None of these show that gradient training finds such solutions at LM scale. The learnability titles (2611.13594, 2605.28600) are CITED-ONLY.

## Controlled comparisons found

None with numbers in accessible text. This cluster is theory.
- Empirical claims seen: 2503.03961 says the Θ(log n) depth requirement "closely matches" trained transformers (abstract, no numbers).
- 2610.09759: ProsQA from 12% with 1 Euler step to ~97% with longer rollouts, 2 layers / ~15.7M params, trained with 5 steps (snippet). This is a within-model step sweep, not a matched baseline. Matching: not stated.

## Conflict check: Serial Scaling Hypothesis (2507.12549) vs Unrolled Flow Models (2610.09759)

**Verdict: no formal conflict.** Evidence strength: moderate. The SSH side comes from a FULL read of the precursor paper; the UFM side only from abstract snippets.

1. The SSH/precursor theorem's hypotheses are:
   - the per-step network is TC0;
   - it computes the **exact score** of a forward-noised distribution;
   - sampling is in the **infinite-time limit**, where exactness gives an n-independent O(d²) step bound;
   - a constant probability margin.

   The conclusion follows *because* exact scores make sampling converge in O(1) steps in n.
2. The UFM theorem, per its snippet, exhibits a flow whose vector field is a hand-constructed 2-layer transformer: prompt caching, then linear attention propagating state along cached edges. The number of Euler steps grows with target distance.
   - This field is not claimed to be the score/velocity of any noising process. Its training objective (a final-answer loss through the latent rollout) explicitly departs from per-time-point supervision.
   - It falls on the "bad diffusion" (non-score) side of Liu's own dichotomy, where Liu proves even more: Turing-completeness.
3. Mechanistically, UFM's construction is a looped 2-layer transformer iterated O(distance) times. That matches 2503.03961 (depth growing with n solves connectivity) and 2505.12514 (D continuous-thought steps solve reachability).
4. The papers *agree* on the empirical point. UFM reports that standard flow LMs trained per time point do not benefit from extra steps, which is what SSH predicts for well-trained score/flow models.
5. Residual open issues:
   - (a) If the ICLR SSH version covers "good" approximate scores, how far from the score a model must drift to gain serial power is unquantified.
   - (b) The UFM theorem's precision/width assumptions were not readable.
   - (c) Whether a *trained* UFM implements the constructed algorithm is not shown in accessible text.

## Open questions

- Approximate-score version of the SSH bound: how much score error unlocks serial power?
- Do Zhang's compressed-loop limits apply to looped LMs with a full KV cache? reviewer: probably not, since they carry full sequence state.
- Learnability: do trained looped models realize the Θ(log n) or polylog constructions? The relevant papers (2611.13594, 2605.28600) are CITED-ONLY.
- Discrete diffusion: reconcile Liu's TC0 conjecture with Svete & Sabharwal's log-step regular-language result. Committed tokens act as carried state.

## Access log

- **Blocked (DNS/proxy):** proceedings.iclr.cc, proceedings.neurips.cc, proceedings.mlr.press, papers.cool, par.nsf.gov, yuxi-liu-wired.github.io (github.io pages fail), aclanthology.org (403), www.jmlr.org (403), www.semanticscholar.org (403). arXiv, openreview and huggingface were not tried, per the brief.
- **Worked:** WebSearch, until the shared 200-call budget was exhausted mid-cluster. github.com and raw.githubusercontent.com work, and git partial clone over the git proxy worked; this is how the Liu precursor PDF and essay were obtained. api.github.com is not enabled for unattached repos.
- **Seeds:** all 7 verified.
  - 2503.03961, 2507.12549 and 2605.30757 were found on the first search.
  - 2509.25239 and 2505.19245 failed on the first two standard searches and were found with an extended search.
  - 2610.25998 and 2607.13031 were found with extended search.
- **Not done (budget):** dedicated searches for few-step diffusion theory beyond what clusters A1/A2 hold. Also exact theorem text for Saunshi (2502.17416) and Giannou (2301.13196); see cluster B notes.
