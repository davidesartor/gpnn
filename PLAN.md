# Review plan (subagents)

> **Status 2026-12-01:** the reduced-access pass is complete (REVIEW.md, CORE_IDEAS.md, graph/, VERIFICATION.md). A full-text pass is still to do; see the bottom of LOG.md.

Layout: notes/<arxiv_id>.md (per-paper schema), graph/{nodes.csv,edges.csv,maps/}, REVIEW.md, CORE_IDEAS.md, LOG.md.

Parallel cluster agents (each: verify the seeds -> read full text -> notes -> mine related work + reference list -> forward citations via Semantic Scholar -> iterate until <5% new per round):
- A: diffusion & flow LMs, including looped diffusion (seeds: SEDD, MDLM, LLaDA, BD3, Dream, Mercury, LLaDA2.0, Duo II, DiffusionGemma, LoopMDM, Recursive MDM, CoFRe, ALoDLM, Looped UDLM, FM/flow-LM seeds). Too big for one agent, so split into A1 (discrete diffusion LMs), A2 (looped diffusion), A3 (flow matching / flow LMs).
- B: looped / recurrent-depth LMs at scale
- C: small recursive reasoners (HRM, TRM, Looped Flows, FRM, EqR, Unrolled Flows, ...)
- D: theory (expressivity, space limits, serial scaling)
- E: adaptive depth / halting + latent reasoning (lighter coverage)
After that, in sequence:
- G: citation graph, built only from the parsed reference lists of FULL/PARTIAL notes -> edges.csv, nodes.csv, per-cluster mermaid/graphviz maps, top-40 overview, hubs and gaps
- S: synthesis (REVIEW.md, CORE_IDEAS.md), written by me from the notes
- V: verification agent, re-checks at least 20% of the numeric claims in REVIEW.md against the source text
