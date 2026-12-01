# LOG

## 2026-12-01 — session start
- Network check: arxiv.org and api.semanticscholar.org are blocked by the session's network policy (proxy 403 from shell; DNS failure from WebFetch).
- WebSearch works but returns only short snippets, not enough for FULL/PARTIAL reads.
- No papers read yet. Review paused until full-text access is enabled.

## 2026-12-01 — user away; proceeding in reduced mode
- Also unreachable via WebFetch: huggingface.co, openreview.net. github.com is reachable.
- Decision: run the cluster agents on WebSearch snippets plus GitHub READMEs, and try publisher proceedings hosts (PMLR, NeurIPS, ACL, JMLR) for full text. Every note carries an honest read_status. The citation graph can't be built from reference lists without full text (see graph/README.md once it is written).
- Six cluster agents launched: A1 diffusion LMs, A2 looped diffusion, A3 flow, B looped LMs, C recursive reasoners, D+E theory and halting/latent. Shared rules are in AGENT_BRIEF.md.
