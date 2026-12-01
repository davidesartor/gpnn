---
id: liu2025-perfect-diffusion-tc0 (possibly arXiv 2507.12469 per cluster A1's addendum in notes/2507.12549.md; not verified by me)
title: "Perfect diffusion is TC0 – Bad diffusion is Turing-complete"
authors: Yuxi Liu
affiliations: Berkeley Artificial Intelligence Research Lab, UC Berkeley (PDF)
date: 2025-04-18 (PDF dateline; header "arXiv:submit/6368478 [cs.CC]")
venue: preprint; companion/precursor to the Serial Scaling Hypothesis [2507.12549]
url: https://raw.githubusercontent.com/yuxi-liu-wired/yuxi-liu-wired.github.io/deploy/essays/posts/perfect-diffusion-tc0-bad-diffusion-tc/figure/paper.pdf
read_status: FULL (8-page PDF hosted in the author's GitHub blog repo, plus the companion essay index.html from the same repo)
sources_used: [git partial clone of github.com/yuxi-liu-wired/yuxi-liu-wired.github.io (branch deploy), raw.githubusercontent.com .../figure/paper.pdf, essay index.html in the same repo; WebSearch snippet pointing to the essay]
cluster: D-theory
---
- **One-sentence claim:** The paper proves a dichotomy for score-based diffusion language models:
  - A TC0 family of score networks that computes the score *exactly* can only solve problems in (non-uniform) TC0, even in the infinite-time limit.
  - A network with no score-matching requirement can simulate any counter machine, and hence any Turing machine (abstract, PDF).
- **Method (knob):** outer denoising steps N (SMLD / DDPM), with a TC0 backbone per step.
- **Precise theorem (PDF, "Main theorem"):**
  - Hypothesis 1: a TC0 family of score networks f_{θ,n}(x, t | x_1..x_n), with O(1) depth and poly(n) width.
  - Hypothesis 2: the network *exactly* computes the score function of some initial distribution ρ_{0,n} with bounded first moment E‖x0‖ ≤ 1.
  - Conclusion: if the family solves a prefix language-modeling problem "at the limit of infinite time SMLD with constant probability bound", the problem is in TC0.
  - "Constant probability bound" means p(x_correct) > p(x') + ε for every x' ≠ x_correct.
  - Tokens are read out by quantizing R^d into regions.
  - The essay notes that the backbone need not be feed-forward: any score network whose forward pass is in TC0 qualifies, including transformers and SSMs.
- **Proof idea (PDF):**
  - A TV bound from [LY24] gives TV(ρ_DDPM,T, ρ) ≤ c·d(log T)^3/T + c·ε_score·√(log T) (essay version of the inequality).
  - With ε_score = 0, T = c·c'·d² steps suffice, and "the key is that T does not increase with n".
  - Derandomize by majority vote over poly samples with a hard-coded seed, citing [HMP+93] and Hoeffding. This gives *non-uniform* TC0 ("non-uniform advice string").
- **Converse construction (PDF/essay):**
  - A smooth, time-independent force field whose Lipschitz constant is bounded by a universal constant implements a "pinball" counter machine. This field is *not* the score of any forward process.
  - Grooves keep the ball on track against noise. Cell size L ≥ O(√ln(NSL)) keeps leakage probability small.
  - A space-O(f(n)) Turing machine maps to a counter machine taking e^{O(f(n))} steps, which requires L ≥ O(√f(n)).
- **Why exactness matters (authors):**
  - The ε_score·√(log T) term *grows* with T, so the proof breaks for inexact scores.
  - Without any score requirement, there is "essentially no constraint" on computational power.
- **Conjectures (authors, unproven):**
  - "Good enough but not perfect" score networks remain TC0-limited.
  - For discrete diffusion (e.g. Austin et al. 2021), "TC0 limitations apply regardless of score network quality" because of the finite state space.
- **Key results:** theory only. Empirical motivation cited by the author: Austin et al. found no perplexity difference between 10 and 1024 diffusion steps; Wewer et al. found Sudoku diffusion fails on hard puzzles unless digits are denoised one at a time. Matching: N/A.
- **Limitations / caveats:**
  - reviewer: the theorem is about sampling the *exact* target distribution of a score model in the infinite-time limit. It says nothing about models trained with non-score objectives (rollout losses, self-conditioning, fixed-point forcing) or models carrying latent state across steps.
  - reviewer: the derandomized class is non-uniform TC0.
  - reviewer: the step count depends on data dimension d (T ∝ d²), which is why the ICLR version's assumption of a "fixed output/intrinsic dimension" matters. That version is seen only in snippets: notes/2507.12549.md.
  - This is the April 2025 precursor; the ICLR 2026 version may differ (e.g. per a snippet, it treats "good" scores as well).
- **Relations:**
  - Precursor/companion of 2507.12549 (stated: "This essay has a companion paper on arXiv"; shared author).
  - Its "bad diffusion" side covers the construction in 2610.09759 (inferred, reviewer; see clusters/D-theory.md).
  - Its discrete-diffusion conjecture is in tension with Svete & Sabharwal [2510.13117]: MDMs with log N steps recognize regular languages (inferred, reviewer).
- **Code/weights:** N/A.
