# Relation graph for the "depth as a variable" literature review

> **Read this first.** This is **not a citation graph.** No edge below comes from a parsed reference list. Every edge is either a relation that a cluster agent saw *stated* in a search snippet, README or abstract ("builds on X", "extends X", "critiques X"), or a relation the reviewing agent *inferred*. A stated relation from an abstract or README says the authors relate their work to X; it does not establish that X is in the reference list, and the absence of an edge says nothing about whether one paper cites another.

## Files

| file | contents |
|---|---|
| `nodes.csv` | 167 nodes: 155 notes plus 12 ids that appear only as relation targets (`read_status = NO-NOTE`). Columns: id, title, year, cluster, read_status, in_degree_stated, in_degree_all. |
| `edges.csv` | 265 directed edges: citing_id, cited_id, relation, edge_source, context_snippet (the clause from the note the edge was parsed from). |
| `unresolved.txt` | names in Relations sections that were not mapped to an id, with the reason. |
| `maps/<cluster>.md` | one Mermaid map per cluster (≤40 nodes, isolated nodes dropped and listed). |
| `maps/overview.md` | top 40 nodes by in_degree_all across clusters, coloured by cluster. |

## How it was built

1. **Nodes.** One per `notes/*.md` (id = filename stem; two notes carry extra text in their front-matter `id:` field and the filename was used). Year comes from `date:`, falling back to the arXiv id. `read_status` is normalised to its leading token (e.g. "CITED-ONLY (+ official README…)" → CITED-ONLY).
2. **Relations text.** The `Relations:` bullet of each note (inline or as sub-bullets, bold or not) was extracted up to the `Code/weights` bullet and split into clauses at bullets, top-level `;` and sentence ends (not inside parentheses).
3. **Targets.** arXiv ids were normalised to `NNNN.NNNNN` (version suffixes stripped); slug ids of non-arXiv notes (e.g. `arcprize-hrm-analysis`) were matched literally. Names without an id ("HRM", "TRM", "Huginn", "MDLM", "Duo", "Self-Conditioning", "Svete & Sabharwal", …) were mapped through an alias table built from the notes' titles and short names, only when they were not already next to an explicit id. "Huginn/Ouro line" was mapped to both 2502.05171 and 2510.25741. Ambiguous or note-less names (UpLoop, DEQ, ReMDM, ReDi, …) were logged to `unresolved.txt` instead.
4. **edge_source.** Taken from the parenthetical tag that follows each target: a tag containing "inferred", "reviewer", "MEMORY" or "unverified" → `reviewer-inferred`; otherwise a tag mentioning stated / README / snippet / abstract / cited / listing → `stated`. Mixed tags such as "(stated in GSF snippet …; link to RF inferred, reviewer)" count as inferred. 4 targets had no tag at all and were conservatively labelled `reviewer-inferred`.
5. **Direction.** Notes write relations from their own point of view, sometimes passively ("extended by Y", "critiqued by Y", "precursor of Y", "base for Y"). Those were reversed so that edges always run citing (later) → cited (earlier). Every clause was then read by hand: 34 parser decisions were corrected with explicit overrides (subject-first sentences such as "DiffusionGemma [2608.00146] builds on this"), and 17 mentions were dropped because they record only author overlap, a search hit "(citation only)", or a disambiguation ("not the same paper as …"). The override table is in the build script.
6. **Chronology.** A paper cannot cite a later one, so 43 edges whose citing paper was dated more than a month before the cited paper were reoriented (all are symmetric relations such as "parallel to", "consistent with", "in tension with", written in the older paper's note). Papers within a month of each other keep the direction the note gave.
7. **Deduplication.** One row per unordered pair: when both notes describe the same relation (14 reciprocal pairs, plus same-direction duplicates), the row kept is the stated one if any, then the more specific relation. In-degrees count distinct citing papers.
8. **Relation labels.** builds_on (builds on, uses, based on, precursor/base for), extends (extends, scales, supersedes, follow-up of, improves), contradicts (critiques, challenges, in tension with, undercuts, qualifies), compares_to (compares, baseline, retests, contrasts with), other (related, parallel, consistent with, complements, sibling, cited by).

## Why there are no reference-list edges

The user asked for edges only from parsed reference lists of FULL/PARTIAL papers. In this session arxiv.org, openreview.net, Semantic Scholar's API and huggingface.co were blocked (see `AGENT_BRIEF.md`), so the cluster agents could not fetch paper text. Read status of the 155 notes: ABSTRACT 102, ABSTRACT+README 34, CITED-ONLY 17, UNVERIFIED-ID 1, FULL 1. There are no PARTIAL notes. The single FULL note, `liu2025-perfect-diffusion-tc0` (an 8-page PDF fetched from the author's GitHub repository), does not contain a parsed reference list: it mentions two bracket keys ([LY24], [HMP+93]) and named works (Austin et al. 2021, Wewer et al.) that cannot be resolved to ids without the bibliography. **So `reference-list` edges = 0.** A true citation graph needs reference lists, for example from proceedings PDFs or an unblocked Semantic Scholar API.

## Edge counts

| edge_source | edges |
|---|---|
| reference-list | 0 |
| stated (snippet / README / abstract) | 97 |
| reviewer-inferred | 168 |
| **total** | **265** |

| relation | stated | reviewer-inferred | total |
|---|---|---|---|
| builds_on | 27 | 44 | 71 |
| extends | 28 | 10 | 38 |
| contradicts | 5 | 10 | 15 |
| compares_to | 14 | 12 | 26 |
| other | 23 | 92 | 115 |

12 relation targets have no note (NO-NOTE nodes): `2305.08379`, `2401.08639`, `2403.16995`, `2412.17153`, `2510.04071`, `2510.04573`, `2510.09544`, `2601.15593`, `2606.23567`, `2609.16372`, `2610.27641`, `2611.02666`.

## Hubs

In-degree = number of distinct papers with an edge *into* the node. "Stated" counts only stated edges. With ~1.7 edges per note these are small numbers, and they reflect which relations the cluster agents chose to record, not citation counts.

### Top 15 by stated in-degree

| # | id | short name | cluster | read_status | stated | all |
|---|---|---|---|---|---|---|
| 1 | `2510.04871` | TRM | C-recursive-reasoners | ABSTRACT+README | 11 | 11 |
| 2 | `2602.16813` | FLM / FMLM | A3-flow | ABSTRACT+README | 7 | 10 |
| 3 | `2506.21734` | HRM | C-recursive-reasoners | ABSTRACT+README | 7 | 7 |
| 4 | `2502.05171` | Huginn | B-looped-lm | ABSTRACT+README | 6 | 8 |
| 5 | `2510.25741` | Ouro | B-looped-lm | ABSTRACT+README | 6 | 7 |
| 6 | `2506.10892` | Duo | A1-diffusion-lm | ABSTRACT+README | 3 | 6 |
| 7 | `gemini-diffusion` | Gemini Diffusion | A1-diffusion-lm | ABSTRACT | 3 | 3 |
| 8 | `2406.07524` | MDLM | A1-diffusion-lm | ABSTRACT+README | 2 | 7 |
| 9 | `2208.04202` | Analog Bits / self-cond. | A2-looped-diffusion | ABSTRACT | 2 | 5 |
| 10 | `2209.15571` | Stoch. Interpolants | A3-flow | ABSTRACT | 2 | 5 |
| 11 | `2410.18514` | MDM scaling (Nie) | A1-diffusion-lm | ABSTRACT | 2 | 4 |
| 12 | `2605.26106` | LoopMDM | A2-looped-diffusion | ABSTRACT | 2 | 4 |
| 13 | `2602.12233` | Categorical Flow Maps | A3-flow | ABSTRACT | 2 | 2 |
| 14 | `2605.10938` | ELF | A3-flow | ABSTRACT | 2 | 2 |
| 15 | `2406.07507` | Flow Map Matching | A3-flow | ABSTRACT | 1 | 6 |

### Top 15 by in-degree (all edges)

| # | id | short name | cluster | read_status | stated | all |
|---|---|---|---|---|---|---|
| 1 | `2510.04871` | TRM | C-recursive-reasoners | ABSTRACT+README | 11 | 11 |
| 2 | `2602.16813` | FLM / FMLM | A3-flow | ABSTRACT+README | 7 | 10 |
| 3 | `2502.05171` | Huginn | B-looped-lm | ABSTRACT+README | 6 | 8 |
| 4 | `2406.07524` | MDLM | A1-diffusion-lm | ABSTRACT+README | 2 | 7 |
| 5 | `2506.21734` | HRM | C-recursive-reasoners | ABSTRACT+README | 7 | 7 |
| 6 | `2510.25741` | Ouro | B-looped-lm | ABSTRACT+README | 6 | 7 |
| 7 | `2406.07507` | Flow Map Matching | A3-flow | ABSTRACT | 1 | 6 |
| 8 | `2506.10892` | Duo | A1-diffusion-lm | ABSTRACT+README | 3 | 6 |
| 9 | `2208.04202` | Analog Bits / self-cond. | A2-looped-diffusion | ABSTRACT | 2 | 5 |
| 10 | `2209.15571` | Stoch. Interpolants | A3-flow | ABSTRACT | 2 | 5 |
| 11 | `2310.07923` | CoT expressivity | D-theory | ABSTRACT | 0 | 5 |
| 12 | `2503.09573` | Block Diffusion | A1-diffusion-lm | ABSTRACT+README | 0 | 5 |
| 13 | `2210.02747` | Flow Matching | A3-flow | ABSTRACT | 0 | 4 |
| 14 | `2212.11972` | RIN | A2-looped-diffusion | ABSTRACT | 0 | 4 |
| 15 | `2410.18514` | MDM scaling (Nie) | A1-diffusion-lm | ABSTRACT | 2 | 4 |

Ties at the cut-off are broken by in_degree_all, then by id.

## Cross-cluster analysis

Edge counts by cluster of the citing paper (rows) and the cited paper (columns), all edges (stated in parentheses).

| citing \ cited | A1 | A2 | A3 | B | C | D | E | no |
|---|---|---|---|---|---|---|---|---|
| A1-diffusion-lm | 45 (14) | · | · | · | · | 2 (1) | · | 2 (2) |
| A2-looped-diffusion | 2 (1) | 26 (5) | 3 (2) | 2 (2) | 6 (2) | · | 1 (0) | · |
| A3-flow | 2 (1) | 3 (0) | 39 (17) | · | 2 (0) | · | · | 2 (2) |
| B-looped-lm | · | · | · | 43 (17) | · | · | 3 (2) | · |
| C-recursive-reasoners | 1 (0) | 2 (0) | 1 (0) | · | 37 (19) | 3 (1) | 1 (0) | · |
| D-theory | · | · | · | 1 (0) | 2 (0) | 13 (2) | 2 (0) | · |
| E-halting-latent | · | · | · | · | · | · | 11 (2) | · |
| no-note | 4 (2) | 2 (2) | 2 (1) | · | · | · | · | · |

214 of 265 edges (81%) stay within one cluster. Each cluster agent mostly recorded relations to papers in its own cluster, so the near-diagonal matrix is partly a by-product of how the notes were written.

### Theory (D) vs empirical clusters (A1–A3, B, C)

- **D → empirical** (a theory paper relates itself to an empirical one): **3 edges**, 0 stated.
- **empirical → D**: **5 edges**, 2 stated.
- Density: 8 D–empirical edges over 1677 possible pairs = 0.0048, compared with 0.0036 for pairs in two *different* empirical clusters (24/6608) and 0.1153 for pairs within the same empirical cluster (190/1648; unordered pairs). Within D: 13 edges among 13 notes.

| citing | cited | relation | source | context |
|---|---|---|---|---|
| `2505.19245` CoT or Loop? (D-theory) | `2502.17416` Latent thoughts (Saunshi) (B-looped-lm) | contradicts | reviewer-inferred | Qualifies the claim attributed to Saunshi et al. [2502.17416] that loops can simulate CoT steps, since that ho |
| `2605.30757` CoT vs compressed loop (D-theory) | `2604.21999` UT need memory (C-recursive-reasoners) | other | reviewer-inferred | Empirical companion: "Universal Transformers Need Memory" [2604.21999] (inferred, reviewer). |
| `2607.13031` Seriality gap video (D-theory) | `2507.12549` Serial Scaling Hyp. (C-recursive-reasoners) | extends | reviewer-inferred | Extends 2507.12549 to video (inferred from shared authors and topic; snippet says "follow-up"). |
| `2507.12549` Serial Scaling Hyp. (C-recursive-reasoners) | `liu2025-perfect-diffusion-tc0` Perfect diffusion TC0 (D-theory) | builds_on | stated | Precursor/companion of 2507.12549 (stated: "This essay has a companion paper on arXiv"; shared author). |
| `2510.13117` MDLM reasoning (Svete) (A1-diffusion-lm) | `2505.18948` Padding expressivity (D-theory) | builds_on | stated | Svete & Sabharwal [2510.13117] reuse padded looped transformers as the equivalent of masked diffusion models ( |
| `2510.13117` MDLM reasoning (Svete) (A1-diffusion-lm) | `liu2025-perfect-diffusion-tc0` Perfect diffusion TC0 (D-theory) | contradicts | reviewer-inferred | Its discrete-diffusion conjecture is in tension with Svete & Sabharwal [2510.13117]: MDMs with log N steps rec |
| `2610.09759` Unrolled Flow Models (C-recursive-reasoners) | `2503.03961` Log-depth TF (D-theory) | other | reviewer-inferred | Consistent with the 2610.09759 reachability construction, where integration steps grow with distance (inferred |
| `2610.09759` Unrolled Flow Models (C-recursive-reasoners) | `liu2025-perfect-diffusion-tc0` Perfect diffusion TC0 (D-theory) | other | reviewer-inferred | Its "bad diffusion" side covers the construction in 2610.09759 (inferred, reviewer; see clusters/D-theory.md). |

Caveats on the cluster labels: several papers whose content is theory sit in empirical clusters because that is the cluster agent that handled them, e.g. the Serial Scaling Hypothesis `2507.12549` and Unrolled Flow Models `2610.09759` (cluster C), Svete & Sabharwal `2510.13117` (A1), and Saunshi et al. `2502.17416` (B). Of the D–empirical edges above, most have one of these theory-flavoured papers at the "empirical" end, so D-to-*truly-empirical* contact is even thinner than the counts suggest (7 of the 8 edges involve one of these four). Cluster E (halting / latent reasoning) is excluded from both sides, as the question specifies.

**Verdict on "theory and empirical LM papers barely cite each other": untestable with these data.** It is a claim about citations, and this graph contains no citations (0 reference-list edges). The proxy is *consistent* with it: only 8 of 265 relation edges (3%) connect D with A1–A3/B/C, only 2 of those are stated, and none of the stated ones links a theory paper to a mainstream empirical LM (Huginn, Ouro, MDLM, LLaDA, TRM…). However, the proxy does **not** single out theory–empirical contact as unusually sparse: the D–empirical density (0.0048) is about the same as the density between two different empirical clusters (0.0036); both are roughly 24× below within-cluster density (0.1153). So in these notes *every* cross-cluster boundary is thin, not specifically the theory/empirical one. The proxy is also biased in two ways: (a) agents mostly recorded within-cluster relations, and (b) the D notes are mostly ABSTRACT-level, and abstracts rarely name the empirical systems a theory paper cites. A stated relation in an abstract or README is not a citation, and a missing relation is not evidence of a missing citation. To test the claim, fetch the reference lists of the 13 D papers and of a sample of B/C/A papers (for example from proceedings PDFs) and count the actual citations in each direction.

## Parsing problems and known limitations

- Relations are free text in several formats (inline lists, sub-bullets, bold headers, passive voice). The parser handles these, but direction needed 34 manual overrides and 17 mentions were dropped; a few relation labels were also set by hand (e.g. "contrasts with" a design → compares_to, not contradicts).
- 4 targets carried no stated/inferred tag; they are labelled reviewer-inferred.
- 10 name mentions were left unresolved (see `unresolved.txt`): BeNice, CNFs, DEQ, ReDi, ReMDM, UpLoop, looped transformers.
- Front-matter quirks: `liu2025-perfect-diffusion-tc0` and `deebert-acl2020` have commentary in their `id:` field (the filename was used); two notes have commentary after the cluster name (only the first token was used); one note is cluster C but says its primary home is probably D (kept as C).
- Some relations mention ids with no note (e.g. TESS 2305.08379, GET 2401.08639, LaDiR 2510.04573). They appear as NO-NOTE nodes with unknown cluster.
- Edge direction for symmetric relations ("parallel", "sibling", "consistent with") is a convention (later → earlier) and carries no citation meaning.
- Scripts: `graph/scripts/build_graph.py` and `graph/scripts/build_maps.py` (they pass an intermediate graph.json through a scratch directory; set the paths at the top before re-running). Re-running them regenerates every file in `graph/`.

## Map index

| map | notes | shown | isolated (dropped) | cross-cluster neighbours shown | edges drawn | stated |
|---|---|---|---|---|---|---|
| [A1-diffusion-lm](maps/A1-diffusion-lm.md) | 30 | 30 | 0 | 10 | 55 | 19 |
| [A2-looped-diffusion](maps/A2-looped-diffusion.md) | 20 | 20 | 0 | 18 | 47 | 14 |
| [A3-flow](maps/A3-flow.md) | 28 | 27 | 1 | 9 | 54 | 23 |
| [B-looped-lm](maps/B-looped-lm.md) | 30 | 29 | 1 | 5 | 49 | 21 |
| [C-recursive-reasoners](maps/C-recursive-reasoners.md) | 21 | 21 | 0 | 12 | 55 | 22 |
| [D-theory](maps/D-theory.md) | 13 | 13 | 0 | 7 | 23 | 4 |
| [E-halting-latent](maps/E-halting-latent.md) | 13 | 13 | 0 | 6 | 18 | 4 |
| [overview](maps/overview.md) | – | 38 | – | – | 48 | 23 |
