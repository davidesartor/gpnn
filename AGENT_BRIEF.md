# Shared brief for the cluster agents (read this fully first)

Goal: rigorous literature review, "depth as a variable": looped/recurrent-depth transformers, small recursive reasoners, theory of looping, diffusion and flow LMs (especially looped or recurrent diffusion), and adaptive depth. Today is 2026-12-01; cover work through Nov 2026.

## HARD ACCESS CONSTRAINTS in this session (verified)
- BLOCKED: arxiv.org (including the html/pdf pages and export.arxiv.org), api.semanticscholar.org, openreview.net, huggingface.co. Do not retry them. Do not use proxy or reader services (r.jina.ai and the like) to get around the block; that is forbidden.
- WORKS: WebSearch (gives titles plus short snippets), WebFetch on github.com (READMEs, repo files, raw.githubusercontent.com).
- MAY WORK (try each host once and log the result): publisher or proceedings sites such as proceedings.mlr.press, proceedings.neurips.cc / papers.nips.cc, aclanthology.org, jmlr.org, openaccess.thecvf.com, www.semanticscholar.org (the website, not the API), and project pages on github.io. If one works, use it for a real FULL/PARTIAL read of the papers it hosts. If the WebFetch error says the host is not allowed, stop trying that host.
- Note that WebFetch answers through a small model. For exact numbers, ask it to quote the table rows verbatim.

## Honesty rules (most important)
- Never state a result you did not actually read in a tool output during this session. Your prior knowledge must be tagged [MEMORY, unverified] and kept out of "Key results".
- read_status values:
  - FULL / PARTIAL(sections): only when the paper text itself was fetched (for example from a proceedings PDF).
  - ABSTRACT: claims come only from search snippets or abstract text.
  - ABSTRACT+README: plus the official code README.
  - CITED-ONLY: you only know that the paper exists (title/ID confirmed), nothing about its content.
  - UNVERIFIED-ID: the seed arXiv ID could not be confirmed to exist.
- Seed IDs from 2026 (26xx.xxxxx) may be wrong or may not exist. Verify each by search (try arXiv ID plus the name, then the name alone). If you can't confirm it, write a stub note with read_status UNVERIFIED-ID and say what you tried.
- For every number, give its provenance (for example "abstract", "search snippet", "README table"). If a matched-compute basis is stated, record it (stored params / inference FLOPs / train FLOPs / NFE / wall-clock). If it isn't stated, write "matching: not stated in accessible text".

## Note file: notes/<arxiv_id>.md (use the ID with '.', e.g. notes/2510.04871.md; for non-arXiv papers use a short slug)
---
id:
title:
authors:
affiliations:
date:
venue:
url: https://arxiv.org/abs/<id>
read_status:
sources_used: [list of URLs actually fetched or search queries used]
cluster:
---
- One-sentence claim
- Method (which knob: inner depth K / outer steps N / carried state z / local loss / halting)
- Key results (exact numbers + provenance + what is matched)
- Ablations that matter (only if seen; otherwise "not accessible")
- Limitations / caveats (authors' if seen; yours, marked "reviewer:")
- Relations: builds on [ids], contradicts [ids], extends [ids]. Mark each as (stated in snippet/README) or (inferred, reviewer). These are NOT citation-graph edges.
- Code/weights URL (verified = you fetched it in this session; else "unverified")

## Discovery
Beyond the seeds, use WebSearch to find closely related papers in your cluster, especially 2025–2026 follow-ups (queries such as "<method> follow-up 2026", "looped ... arXiv 2026", titles named in snippets). Add the ones that are clearly in scope as notes, aiming for roughly 5–15 additions per cluster. Prefer depth over breadth. Use "standard" search mode by default and "extended" only for 2026 papers that standard search can't find.

## Cluster summary file: clusters/<cluster>.md
- Table of papers handled: id | short name | read_status | verified? | one line
- What's established / contested / hype in this cluster, based only on what you read. Mark the evidence strength.
- Every controlled comparison you found (looped/diffusion vs a matched baseline): paper, numbers, matching type, provenance.
- Conflicts between papers, and open questions.
- Access log: hosts tried and results, seeds that couldn't be verified.
Keep the final message you return to the orchestrator short (<300 words): counts by read_status, key findings, problems.

Do NOT edit files outside notes/ and your own clusters/<cluster>.md. Do NOT git commit; the orchestrator commits.
An older draft review (orientation only, not a source; its claims are unverified) is at /tmp/claude-0/-home-user-gpnn/f548c347-b0e5-55e3-9386-e9e26b2e9654/scratchpad/draft.txt. You can use it for leads, but never copy claims from it as results.
