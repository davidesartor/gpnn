# LOG

## 2026-12-01 — session start
- Network check: arxiv.org and api.semanticscholar.org are blocked by the session's network policy (proxy 403 from shell; DNS failure from WebFetch).
- WebSearch works but returns only short snippets, not enough for FULL/PARTIAL reads.
- No papers read yet. Review paused until full-text access is enabled.

## 2026-12-01 — user away; proceeding in reduced mode
- Also unreachable via WebFetch: huggingface.co, openreview.net. github.com is reachable.
- Decision: run the cluster agents on WebSearch snippets plus GitHub READMEs, and try publisher proceedings hosts (PMLR, NeurIPS, ACL, JMLR) for full text. Every note carries an honest read_status. The citation graph can't be built from reference lists without full text (see graph/README.md once it is written).
- Six cluster agents launched: A1 diffusion LMs, A2 looped diffusion, A3 flow, B looped LMs, C recursive reasoners, D+E theory and halting/latent. Shared rules are in AGENT_BRIEF.md.

## 2026-12-01 — results of the reduced-mode run
**Corpus:** 155 notes (graph/nodes.csv adds 12 ids that have no note).
- FULL: 1. liu2025-perfect-diffusion-tc0, the precursor to the Serial Scaling Hypothesis; its PDF came from the author's GitHub repo.
- ABSTRACT+README: 34.
- ABSTRACT: 102.
- CITED-ONLY: 17. Includes ACT, PonderNet, CALM, Mixture-of-Depths, DeeBERT, Coconut, several 2025–26 adaptive-latent titles, and four theory learnability titles.
- UNVERIFIED-ID: 1 (Depth-Adaptive Transformer, Elbayad et al. 2020).
- PARTIAL: 0.

**Seeds:** every seed arXiv ID was confirmed to exist. Corrections to the seed list:
- 2211.15089 is CDCD, not a flow paper.
- 2402.04997 is "Generative Flows on Discrete State-Spaces".
- 2610.05538 (LiFT) is an image DiT.
- 2512.10858 is von Rütte et al., scaling behaviour of discrete DLMs.
- 2505.19245 says it is superseded by 2509.25239.

**Not accessible (blocked):**
- arxiv.org, export.arxiv.org, api.semanticscholar.org, www.semanticscholar.org, openreview.net, huggingface.co
- proceedings.mlr.press, proceedings.neurips.cc, papers.nips.cc, proceedings.iclr.cc, jmlr.org, aclanthology.org, par.nsf.gov
- arcprize.org, neurips.cc, icml.cc, every *.github.io project page, sites.google.com

**Accessible:** WebSearch (until the per-session search budget ran out mid-run, so cluster E rests on GitHub only) and github.com / raw.githubusercontent.com.

**Citation graph:** 0 reference-list edges. The graph is built from 265 stated or reviewer-inferred relations; see graph/README.md.

**Verification:** 86 of about 125 numeric claims checked (69%).
- 18 VERIFIED-SOURCE, 54 CONSISTENT-WITH-NOTE, 10 MISMATCH (wording drift, mostly a dropped "up to"), 4 UNTRACEABLE.
- All corrections have been applied to REVIEW.md and CORE_IDEAS.md (see VERIFICATION.md).

**Still to do once access is enabled (priority order):**
1. FULL reads of the cluster A2 seeds: LoopMDM, R-MDM, CoFRe, ALoDLM, Looped UDLM, FReDA.
2. FULL reads of Looped Flows, FRM, Unrolled Flows, and the ICLR version of the SSH paper.
3. FULL reads of the B-cluster controlled studies: Closing the Loop, Done Right I/II, Iso-depth, LoopMoE, Loopies.
4. TRM, HRM, and 2512.11847.
5. Parse the reference lists into graph/edges.csv with edge_source=reference-list.
6. Turn the CITED-ONLY entries in cluster E into at least ABSTRACT notes.
7. Follow up the leads listed at the end of clusters/A3-flow.md and the CITED-ONLY titles in clusters/B-looped-lm.md.
