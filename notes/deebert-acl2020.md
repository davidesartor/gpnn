---
id: deebert-acl2020 (arXiv ID not confirmed; [MEMORY, unverified] 2004.12993)
title: "DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference"
authors: Ji Xin et al. [MEMORY, unverified] (the README links huggingface.co/ji-xin)
affiliations: University of Waterloo (castorini) [inferred from GitHub org, unverified]
date: 2020
venue: ACL 2020 (official README links aclweb.org/anthology/2020.acl-main.204)
url: https://www.aclweb.org/anthology/2020.acl-main.204/
read_status: CITED-ONLY (+ official README; aclanthology.org blocked by the proxy, HTTP 403)
sources_used: [https://raw.githubusercontent.com/castorini/DeeBERT/master/README.md, curl https://aclanthology.org/2020.acl-main.204.pdf (403)]
cluster: E-halting-latent
---
- **One-sentence claim:** dynamic early exiting to accelerate BERT inference (title/README). No details accessible.
- **Method (knob):** early exit (per-input halting over a fixed encoder stack).
- **Key results:** not accessible.
- **Ablations:** not accessible.
- **Limitations / caveats:** encoder-only classification. reviewer: not directly applicable to autoregressive decoding (no KV-cache issue).
- **Relations:** sibling of CALM [2207.07061] and the depth-adaptive transformer (inferred).
- **Code/weights:** https://github.com/castorini/DeeBERT (verified; README fetched). Also in HF transformers research_projects/deebert (README).
