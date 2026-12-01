---
id: arcprize-hrm-analysis
title: The Hidden Drivers of HRM's Performance on ARC-AGI (ARC Prize blog)
authors: ARC Prize Foundation team
affiliations: ARC Prize Foundation
date: 2025-08-15
venue: blog (arcprize.org/blog/hrm-analysis)
url: https://arcprize.org/blog/hrm-analysis
read_status: ABSTRACT (search snippets only; WebFetch of arcprize.org failed with ENOTFOUND, host not allowed)
sources_used: [WebFetch https://arcprize.org/blog/hrm-analysis (FAILED), WebSearch "arcprize.org HRM analysis ARC-AGI-1 semi-private 32% ...", WebSearch "tiny recursive model ablation deep supervision vs recursion ..."]
cluster: C-recursive-reasoners
---
- **One-sentence claim:** HRM's ARC score comes mainly from the training-time "outer loop" refinement (deep supervision) and from task augmentation / puzzle embeddings, not from the H/L hierarchy (search snippet).
- **Method:** Re-ran HRM on the ARC semi-private sets and ablated its components.
- **Key results (all from search snippets):**
  - Semi-private: ARC-AGI-1 32% (100 tasks, 9h16m, $148.50 total, $1.48/task); ARC-AGI-2 2%. The paper's claimed public-eval figure was 41%.
  - A regular transformer of similar size comes within about 5 pp of HRM on ARC-AGI-1, without hyperparameter tuning.
  - As quoted in the TRM paper via snippet: deep supervision roughly doubled accuracy (about 19% to 39%), while hierarchical recursion added little over a single forward pass (35.7% to 39.0%).
  - The blog likens the approach to "ARC-AGI without pretraining" (Liao & Gu '24).
  - Matching: parameter-matched ("similarly sized") per snippet. FLOPs: not stated in accessible text.
- **Ablations that matter:**
  - Outer-loop refinement at training time matters most.
  - The number of augmentations and the puzzle-embedding (transductive) setup were also studied [MEMORY, unverified details; snippets do not give the numbers].
- **Limitations / caveats:** reviewer: I could not read the blog itself, so the exact ablation numbers rest on snippets and the TRM paper's quotation.
- **Relations:** critiques 2506.21734 (stated). Cited by 2510.04871 as motivation (stated in snippet).
- **Code/weights:** unverified.
