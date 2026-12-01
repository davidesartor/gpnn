#!/usr/bin/env python3
"""Mermaid maps + README for graph/. Reads graph/nodes.csv, graph/edges.csv and scratchpad graph.json."""
import csv, json, os, re, shutil, subprocess
from collections import Counter, defaultdict

REPO = '/home/user/gpnn'
G = os.path.join(REPO, 'graph')
MAPS = os.path.join(G, 'maps')
SCRATCH = os.path.dirname(os.path.abspath(__file__))
os.makedirs(MAPS, exist_ok=True)

N = {n['id']: n for n in csv.DictReader(open(os.path.join(G, 'nodes.csv'), encoding='utf-8'))}
E = list(csv.DictReader(open(os.path.join(G, 'edges.csv'), encoding='utf-8')))
J = json.load(open(os.path.join(SCRATCH, 'graph.json')))

CLUSTERS = ['A1-diffusion-lm', 'A2-looped-diffusion', 'A3-flow', 'B-looped-lm',
            'C-recursive-reasoners', 'D-theory', 'E-halting-latent']
COLORS = {'A1-diffusion-lm': '#cfe2ff', 'A2-looped-diffusion': '#b6d7a8', 'A3-flow': '#d9d2e9',
          'B-looped-lm': '#ffe599', 'C-recursive-reasoners': '#f4cccc', 'D-theory': '#d0e0e3',
          'E-halting-latent': '#fce5cd', '': '#eeeeee'}
STROKE = {'A1-diffusion-lm': '#3d6bb3', 'A2-looped-diffusion': '#4c8a2e', 'A3-flow': '#674ea7',
          'B-looped-lm': '#b38f00', 'C-recursive-reasoners': '#a61c00', 'D-theory': '#45818e',
          'E-halting-latent': '#b45f06', '': '#888888'}

SHORT = {
    '1603.08983': 'ACT', '1807.03819': 'Universal Transformer', '2107.05407': 'PonderNet', '2207.07061': 'CALM',
    '2208.04202': 'Analog Bits / self-cond.', '2209.03003': 'Rectified Flow', '2209.15571': 'Stoch. Interpolants',
    '2210.02747': 'Flow Matching', '2210.12867': 'DEQ-DDIM', '2211.15089': 'CDCD', '2212.11972': 'RIN',
    '2301.13196': 'Looped TF = computers', '2303.08797': 'Stoch. Interp. framework', '2310.07923': 'CoT expressivity',
    '2310.16834': 'SEDD', '2311.12424': 'Looped TF learn algos', '2402.04997': 'Discrete flows (Campbell)',
    '2404.02258': 'Mixture-of-Depths', '2406.04329': 'MD4', '2406.07507': 'Flow Map Matching', '2406.07524': 'MDLM',
    '2407.15595': 'Discrete Flow Matching', '2409.15647': 'Looped TF length gen.', '2410.12557': 'Shortcut models',
    '2410.18514': 'MDM scaling (Nie)', '2410.20672': 'Relaxed Recursive TF', '2412.03487': 'Kinetic-optimal DFM',
    '2412.06769': 'Coconut', '2502.05171': 'Huginn', '2502.06768': 'Token ordering MDM', '2502.09622': 'DLM theory (Feng)',
    '2502.09992': 'LLaDA', '2502.17416': 'Latent thoughts (Saunshi)', '2503.03961': 'Log-depth TF',
    '2503.09573': 'Block Diffusion', '2505.12514': 'Superposition CoT', '2505.13447': 'MeanFlow',
    '2505.18825': 'Flow-map self-distill', '2505.18948': 'Padding expressivity', '2505.19245': 'CoT or Loop?',
    '2505.20674': 'PonderLM', '2505.23648': 'CoT2', '2506.01928': 'Eso-LM', '2506.10892': 'Duo', '2506.17298': 'Mercury',
    '2506.21734': 'HRM', '2507.02199': 'Decoding Huginn', '2507.10524': 'MoR', '2507.12549': 'Serial Scaling Hyp.',
    '2507.15857': 'Diffusion data-constrained', '2508.02193': 'Seed Diffusion', '2508.15487': 'Dream 7B',
    '2509.23365': 'Superposition dynamics', '2509.25239': 'CoT vs latent thought', '2510.00355': 'HRM perspectives',
    '2510.04871': 'TRM', '2510.06303': 'SDAR', '2510.13117': 'MDLM reasoning (Svete)', '2510.19304': 'Loopholing',
    '2510.25741': 'Ouro', '2511.02886': 'TRM test-time adapt', '2511.03276': 'DLM super data learners',
    '2511.07384': 'Retrofitted recurrence', '2511.08653': 'CGAR', '2511.21581': 'Adaptive latent RL',
    '2512.10858': 'Discrete DLM scaling', '2512.11847': 'TRM on ARC analysis', '2512.15745': 'LLaDA2.0',
    '2512.25014': 'DLM optimal parallel', '2601.10679': 'HRM guessing', '2602.01148': 'Latent CoT limits',
    '2602.12233': 'Categorical Flow Maps', '2602.15014': 'Beyond masked DLM', '2602.16813': 'FLM / FMLM',
    '2602.21185': 'Duo II', '2602.23225': 'DLM parallel decoding', '2603.01331': 'MetaState', '2603.01914': 'AdaPonderLM',
    '2603.02023': 'PonderLM-3', '2603.22075': 'AR vs MDM controlled', '2603.22871': 'HRM dyn. systems',
    '2604.09784': 'Discrete Flow Maps', '2604.11748': 'LangFlow', '2604.11791': 'Looped LM mech. analysis',
    '2604.12946': 'Parcae', '2604.18839': 'DRM', '2604.21106': 'Iso-depth scaling', '2604.21254': 'Hyperloop TF',
    '2604.21999': 'UT need memory', '2604.26985': 'SCMDM', '2605.07721': 'MELT', '2605.07820': 'Scaling CFM',
    '2605.09165': 'Sparse looped LM', '2605.10938': 'ELF', '2605.11125': 'S-FLM', '2605.12466': 'Solve the Loop',
    '2605.18797': 'Fully looped TF', '2605.19376': 'GRAM', '2605.19943': 'PTRM', '2605.20670': 'LT2',
    '2605.21488': 'Equilibrium Reasoners', '2605.26106': 'LoopMDM', '2605.26733': 'STARS',
    '2605.28600': 'Learn to internalize CoT', '2605.30757': 'CoT vs compressed loop', '2605.31215': 'FP-MGM / CoFRe',
    '2606.04438': 'LoopMoE', '2606.08357': 'FReDA', '2606.18022': 'R-MDM', '2606.18206': 'FPRM',
    '2606.24773': 'FMLM+', '2606.27617': 'MLFM', '2606.29150': 'FRM', '2607.00714': 'SC-FMLM (FMLM*)',
    '2607.05722': 'Nemotron Diffusion', '2607.10128': 'Energy-guided RM', '2607.13031': 'Seriality gap video',
    '2607.16051': 'Loop the Loopies', '2608.00146': 'DiffusionGemma', '2608.11233': 'Retrofit recurrent depth',
    '2608.18222': 'Think Shallow Solve Deep', '2608.22244': 'Untied self-cond.', '2609.11801': 'Looped Flows',
    '2609.33947': 'Simple DLM few-step', '2609.39967': 'Limits of RRMs', '2609.40305': 'Looped-DiT',
    '2610.00497': 'Gumbel Straight Flow', '2610.00673': 'Closing the Loop', '2610.04198': 'ALoDLM', '2610.05538': 'LiFT',
    '2610.06666': 'FLaRe', '2610.06833': 'Looped Done Right II', '2610.09416': 'Efficient FLM reasoning',
    '2610.09759': 'Unrolled Flow Models', '2610.19628': 'SC for deep seq. reasoning', '2610.23036': 'Looped Done Right I',
    '2610.25004': 'UpLoop (gated)', '2610.25998': 'Internalize CoT looped', '2610.28559': 'Lafa',
    '2610.30066': 'Looped UDLM', '2610.30068': 'Loopholing All the Way', '2610.37115': 'SERF',
    '2610.41720': 'UpLoop (upcycling)', '2610.42018': 'aFMLM', '2610.42030': 'No Free Loop',
    '2611.13594': 'Graph search depth', '2611.26275': 'dLoop', '2611.32416': 'CSRR',
    'arcprize-hrm-analysis': 'ARC Prize HRM analysis', 'deebert-acl2020': 'DeeBERT',
    'elbayad2020-depth-adaptive': 'Depth-Adaptive TF', 'gemini-diffusion': 'Gemini Diffusion',
    'iclr26-trm-attractor-landscape': 'TRM attractors', 'icml2026-khalil-inference-frontiers': 'Khalil & Kundu',
    'liu2025-perfect-diffusion-tc0': 'Perfect diffusion TC0',
}

def short(i):
    if i in SHORT:
        return SHORT[i]
    t = N[i]['title'] if i in N else ''
    if t:
        return ' '.join(re.sub(r'[^\w\s-]', '', t).split()[:3])
    return i

def mid(i):
    return 'n_' + re.sub(r'[^A-Za-z0-9]', '_', i)

def label(i):
    s = short(i).replace('"', "'").replace('&', 'and')
    sub = i if re.fullmatch(r'\d{4}\.\d{4,5}', i) else (N[i]['year'] if i in N else '')
    return f'{s}<br/>{sub}' if sub else s

RLAB = {'builds_on': 'builds on', 'extends': 'extends', 'contradicts': 'contradicts', 'compares_to': 'compares'}

def mermaid(node_ids, edges, title, legend_extra=''):
    lines = ['```mermaid', 'flowchart LR']
    used = set()
    for i in node_ids:
        c = N[i]['cluster'] if i in N else ''
        cls = 'c_' + re.sub(r'[^A-Za-z0-9]', '_', c or 'none')
        lines.append(f'  {mid(i)}["{label(i)}"]:::{cls}')
        used.add(cls)
    for e in edges:
        a, b = mid(e['citing_id']), mid(e['cited_id'])
        lab = RLAB.get(e['relation'])
        if e['edge_source'] == 'stated':
            arrow = f'-->|{lab}|' if lab else '-->'
        else:
            arrow = f'-.->|{lab}|' if lab else '-.->'
        lines.append(f'  {a} {arrow} {b}')
    for c in CLUSTERS + ['']:
        cls = 'c_' + re.sub(r'[^A-Za-z0-9]', '_', c or 'none')
        if cls in used:
            lines.append(f'  classDef {cls} fill:{COLORS[c]},stroke:{STROKE[c]},color:#111')
    lines.append('```')
    return '\n'.join(lines)

LEGEND = ('Arrows point from the later paper to the earlier one it relates to (citing → cited). '
          '**Solid** = relation stated in a snippet/README/abstract (not a verified citation); '
          '**dashed** = reviewer-inferred. Unlabelled arrows are loose relations ("related", "parallel", "consistent with"). '
          'No arrow comes from a parsed reference list (none exist, see ../README.md).')

deg = Counter()
for e in E:
    deg[e['citing_id']] += 1; deg[e['cited_id']] += 1

def in_cl(i, c):
    return i in N and N[i]['cluster'] == c

summary_rows = []
for c in CLUSTERS:
    members = [i for i in N if in_cl(i, c)]
    ce = [e for e in E if in_cl(e['citing_id'], c) or in_cl(e['cited_id'], c)]
    connected = {x for e in ce for x in (e['citing_id'], e['cited_id']) if in_cl(x, c)}
    isolated = sorted(set(members) - connected)
    ext = Counter()
    for e in ce:
        for x in (e['citing_id'], e['cited_id']):
            if not in_cl(x, c):
                ext[x] += 1
    own = sorted(connected, key=lambda i: (-deg[i], i))
    cap = 40
    own = own[:cap]
    room = cap - len(own)
    ext_sel = [i for i, _ in sorted(ext.items(), key=lambda kv: (-kv[1], -deg[kv[0]], kv[0]))][:max(0, room)]
    keep = set(own) | set(ext_sel)
    me = [e for e in ce if e['citing_id'] in keep and e['cited_id'] in keep]
    dropped_ext = sorted(set(ext) - set(ext_sel))
    st = sum(1 for e in me if e['edge_source'] == 'stated')
    n_intra = sum(1 for e in me if in_cl(e['citing_id'], c) and in_cl(e['cited_id'], c))
    md = [f'# {c}: relation map', '',
          f'{len(members)} notes in this cluster; {len(connected)} have at least one relation edge and are shown. '
          f'{len(ext_sel)} papers from other clusters (or without a note) that connect to it are also shown, coloured by their cluster. '
          f'{len(me)} edges drawn ({st} stated, {len(me) - st} reviewer-inferred; {n_intra} within the cluster).', '',
          LEGEND, '', mermaid(own + ext_sel, me, c), '']
    if isolated:
        md += ['**Isolated (no relation edges, not drawn):** ' + ', '.join(f'`{i}` {short(i)}' for i in isolated), '']
    if dropped_ext:
        md += ['**Cross-cluster neighbours left out to stay within 40 nodes:** ' + ', '.join(f'`{i}`' for i in dropped_ext), '']
    md += ['Colour key: ' + ', '.join(f'{k} = {COLORS[k]}' for k in CLUSTERS) + ', no note = #eeeeee.', '']
    open(os.path.join(MAPS, f'{c}.md'), 'w', encoding='utf-8').write('\n'.join(md))
    summary_rows.append((c, len(members), len(connected), len(isolated), len(ext_sel), len(me), st))

# overview: top 40 by in_degree_all (ties: stated in-degree, total degree, id)
rank = sorted(N, key=lambda i: (-int(N[i]['in_degree_all']), -int(N[i]['in_degree_stated']), -deg[i], i))
top = [i for i in rank if deg[i] > 0][:40]
ts = set(top)
oe = [e for e in E if e['citing_id'] in ts and e['cited_id'] in ts]
iso_top = [i for i in top if not any(i in (e['citing_id'], e['cited_id']) for e in oe)]
top_drawn = [i for i in top if i not in iso_top]
oe_st = sum(1 for e in oe if e['edge_source'] == 'stated')
md = ['# Overview: the 40 most-related-to papers across clusters', '',
      f'Top 40 nodes by `in_degree_all` (ties broken by stated in-degree, then total degree). '
      f'{len(oe)} edges among them ({oe_st} stated, {len(oe) - oe_st} reviewer-inferred). '
      + (f'{len(iso_top)} of the 40 have no edge to another top-40 node and are not drawn: '
         + ', '.join(f'`{i}`' for i in iso_top) + '.' if iso_top else ''), '',
      LEGEND, '',
      'Colour key (node fill): ' + ', '.join(f'{c} = `{COLORS[c]}`' for c in CLUSTERS) + ', no note = `#eeeeee`.', '',
      mermaid(top_drawn, oe, 'overview'), '']
if shutil.which('dot'):
    md += ['An SVG rendering is in [overview.svg](overview.svg).', '']
else:
    md += ['Graphviz `dot` is not installed in this environment, so no overview.svg was rendered.', '']
open(os.path.join(MAPS, 'overview.md'), 'w', encoding='utf-8').write('\n'.join(md))

# ------------------------------------------------------------- README statistics
src = Counter(e['edge_source'] for e in E)
rel = Counter(e['relation'] for e in E)
rel_src = Counter((e['relation'], e['edge_source']) for e in E)
rs = Counter(N[i]['read_status'] for i in N)
notes_n = sum(1 for i in N if N[i]['read_status'] != 'NO-NOTE')
nonote = sorted(i for i in N if N[i]['read_status'] == 'NO-NOTE')

def tops(key, k=15):
    r = sorted(N, key=lambda i: (-int(N[i][key]), -int(N[i]['in_degree_all']), i))
    return [i for i in r if int(N[i][key]) > 0][:k]

def cl(i):
    return N[i]['cluster'] if i in N else ''
matrix = Counter((cl(e['citing_id']) or 'no-note', cl(e['cited_id']) or 'no-note') for e in E)
matrix_st = Counter((cl(e['citing_id']) or 'no-note', cl(e['cited_id']) or 'no-note') for e in E if e['edge_source'] == 'stated')
EMP = ['A1-diffusion-lm', 'A2-looped-diffusion', 'A3-flow', 'B-looped-lm', 'C-recursive-reasoners']
d2e = [e for e in E if cl(e['citing_id']) == 'D-theory' and cl(e['cited_id']) in EMP]
e2d = [e for e in E if cl(e['citing_id']) in EMP and cl(e['cited_id']) == 'D-theory']
size = Counter(cl(i) for i in N if i in N and N[i]['read_status'] != 'NO-NOTE')
# density of cross-cluster edges (either direction) per possible pair
def pair_density(a_set, b_set):
    ne = sum(1 for e in E if (cl(e['citing_id']) in a_set and cl(e['cited_id']) in b_set) or (cl(e['citing_id']) in b_set and cl(e['cited_id']) in a_set))
    pairs = sum(size[a] for a in a_set) * sum(size[b] for b in b_set)
    return ne, pairs
dE_n, dE_p = pair_density({'D-theory'}, set(EMP))
# baseline: all distinct-cluster pairs among A1-A3,B,C (empirical-empirical cross-cluster)
ee_n = 0; ee_p = 0
for i, a in enumerate(EMP):
    for b in EMP[i + 1:]:
        n_, p_ = pair_density({a}, {b}); ee_n += n_; ee_p += p_
dS_n, dS_p = pair_density({'D-theory'}, {'D-theory'})
win_n = sum(1 for e in E if cl(e['citing_id']) == cl(e['cited_id']) and cl(e['citing_id']) in EMP)
win_p = sum(size[c] * (size[c] - 1) // 2 for c in EMP)
THEORYISH = {'2507.12549', '2610.09759', '2510.13117', '2502.17416'}
n_theoryish = sum(1 for e in d2e + e2d if THEORYISH & {e['citing_id'], e['cited_id']})
dens_de, dens_ee, dens_win = dE_n / dE_p, ee_n / ee_p, win_n / win_p
if dens_de < 0.67 * dens_ee:
    cmp_txt = 'lower than'
elif dens_de > 1.5 * dens_ee:
    cmp_txt = 'higher than'
else:
    cmp_txt = 'about the same as'


def erow(e):
    return (f"| `{e['citing_id']}` {short(e['citing_id'])} ({cl(e['citing_id'])}) | `{e['cited_id']}` {short(e['cited_id'])} ({cl(e['cited_id'])}) "
            f"| {e['relation']} | {e['edge_source']} | {e['context_snippet'][:110].replace('|', '/')} |")

plog = J['parse_log']
n_override = sum(1 for l in plog if l.startswith('OVERRIDE'))
n_drop = sum(1 for l in plog if l.startswith('DROP'))
n_untag = sum(1 for l in plog if l.startswith('UNTAGGED'))
n_chrono = sum(1 for l in plog if l.startswith('CHRONO'))
n_recip = sum(1 for l in plog if l.startswith('RECIPROCAL'))
unres = J['unresolved']

R = []
R += ['# Relation graph for the "depth as a variable" literature review', '',
      '> **Read this first.** This is **not a citation graph.** No edge below comes from a parsed reference list. '
      'Every edge is either a relation that a cluster agent saw *stated* in a search snippet, README or abstract '
      '("builds on X", "extends X", "critiques X"), or a relation the reviewing agent *inferred*. A stated relation '
      'from an abstract or README says the authors relate their work to X; it does not establish that X is in the '
      'reference list, and the absence of an edge says nothing about whether one paper cites another.', '',
      '## Files', '',
      '| file | contents |', '|---|---|',
      f'| `nodes.csv` | {len(N)} nodes: {notes_n} notes plus {len(nonote)} ids that appear only as relation targets (`read_status = NO-NOTE`). Columns: id, title, year, cluster, read_status, in_degree_stated, in_degree_all. |',
      f'| `edges.csv` | {len(E)} directed edges: citing_id, cited_id, relation, edge_source, context_snippet (the clause from the note the edge was parsed from). |',
      '| `unresolved.txt` | names in Relations sections that were not mapped to an id, with the reason. |',
      '| `maps/<cluster>.md` | one Mermaid map per cluster (≤40 nodes, isolated nodes dropped and listed). |',
      '| `maps/overview.md` | top 40 nodes by in_degree_all across clusters, coloured by cluster. |', '',
      '## How it was built', '',
      '1. **Nodes.** One per `notes/*.md` (id = filename stem; two notes carry extra text in their front-matter `id:` field and the filename was used). '
      'Year comes from `date:`, falling back to the arXiv id. `read_status` is normalised to its leading token '
      '(e.g. "CITED-ONLY (+ official README…)" → CITED-ONLY).',
      '2. **Relations text.** The `Relations:` bullet of each note (inline or as sub-bullets, bold or not) was extracted up to the '
      '`Code/weights` bullet and split into clauses at bullets, top-level `;` and sentence ends (not inside parentheses).',
      '3. **Targets.** arXiv ids were normalised to `NNNN.NNNNN` (version suffixes stripped); slug ids of non-arXiv notes '
      '(e.g. `arcprize-hrm-analysis`) were matched literally. Names without an id ("HRM", "TRM", "Huginn", "MDLM", "Duo", '
      '"Self-Conditioning", "Svete & Sabharwal", …) were mapped through an alias table built from the notes\' titles and short names, '
      'only when they were not already next to an explicit id. "Huginn/Ouro line" was mapped to both 2502.05171 and 2510.25741. '
      'Ambiguous or note-less names (UpLoop, DEQ, ReMDM, ReDi, …) were logged to `unresolved.txt` instead.',
      '4. **edge_source.** Taken from the parenthetical tag that follows each target: a tag containing "inferred", "reviewer", '
      '"MEMORY" or "unverified" → `reviewer-inferred`; otherwise a tag mentioning stated / README / snippet / abstract / cited / listing → `stated`. '
      'Mixed tags such as "(stated in GSF snippet …; link to RF inferred, reviewer)" count as inferred. '
      f'{n_untag} targets had no tag at all and were conservatively labelled `reviewer-inferred`.',
      '5. **Direction.** Notes write relations from their own point of view, sometimes passively ("extended by Y", "critiqued by Y", '
      '"precursor of Y", "base for Y"). Those were reversed so that edges always run citing (later) → cited (earlier). '
      f'Every clause was then read by hand: {n_override} parser decisions were corrected with explicit overrides '
      f'(subject-first sentences such as "DiffusionGemma [2608.00146] builds on this"), and {n_drop} mentions were dropped because they record '
      'only author overlap, a search hit "(citation only)", or a disambiguation ("not the same paper as …"). The override table is in the build script.',
      f'6. **Chronology.** A paper cannot cite a later one, so {n_chrono} edges whose citing paper was dated more than a month before the '
      'cited paper were reoriented (all are symmetric relations such as "parallel to", "consistent with", "in tension with", written in the older paper\'s note). '
      f'Papers within a month of each other keep the direction the note gave.',
      f'7. **Deduplication.** One row per unordered pair: when both notes describe the same relation ({n_recip} reciprocal pairs, plus same-direction duplicates), '
      'the row kept is the stated one if any, then the more specific relation. In-degrees count distinct citing papers.',
      '8. **Relation labels.** builds_on (builds on, uses, based on, precursor/base for), extends (extends, scales, supersedes, follow-up of, improves), '
      'contradicts (critiques, challenges, in tension with, undercuts, qualifies), compares_to (compares, baseline, retests, contrasts with), '
      'other (related, parallel, consistent with, complements, sibling, cited by).', '',
      '## Why there are no reference-list edges', '',
      'The user asked for edges only from parsed reference lists of FULL/PARTIAL papers. In this session arxiv.org, openreview.net, '
      'Semantic Scholar\'s API and huggingface.co were blocked (see `AGENT_BRIEF.md`), so the cluster agents could not fetch paper text. '
      f'Read status of the {notes_n} notes: ' + ', '.join(f'{k} {v}' for k, v in rs.most_common() if k != 'NO-NOTE') + '. '
      'There are no PARTIAL notes. The single FULL note, `liu2025-perfect-diffusion-tc0` (an 8-page PDF fetched from the author\'s GitHub repository), '
      'does not contain a parsed reference list: it mentions two bracket keys ([LY24], [HMP+93]) and named works (Austin et al. 2021, Wewer et al.) '
      'that cannot be resolved to ids without the bibliography. **So `reference-list` edges = 0.** A true citation graph needs reference lists, '
      'for example from proceedings PDFs or an unblocked Semantic Scholar API.', '',
      '## Edge counts', '',
      '| edge_source | edges |', '|---|---|',
      f'| reference-list | 0 |',
      f'| stated (snippet / README / abstract) | {src["stated"]} |',
      f'| reviewer-inferred | {src["reviewer-inferred"]} |',
      f'| **total** | **{len(E)}** |', '',
      '| relation | stated | reviewer-inferred | total |', '|---|---|---|---|']
for r in ['builds_on', 'extends', 'contradicts', 'compares_to', 'other']:
    R.append(f'| {r} | {rel_src[(r, "stated")]} | {rel_src[(r, "reviewer-inferred")]} | {rel[r]} |')
R += ['', f'{len(nonote)} relation targets have no note (NO-NOTE nodes): ' + ', '.join(f'`{i}`' for i in nonote) + '.', '',
      '## Hubs', '',
      'In-degree = number of distinct papers with an edge *into* the node. "Stated" counts only stated edges. '
      'With ~1.7 edges per note these are small numbers, and they reflect which relations the cluster agents chose to record, not citation counts.', '',
      '### Top 15 by stated in-degree', '', '| # | id | short name | cluster | read_status | stated | all |', '|---|---|---|---|---|---|---|']
for k, i in enumerate(tops('in_degree_stated'), 1):
    R.append(f'| {k} | `{i}` | {short(i)} | {cl(i)} | {N[i]["read_status"]} | {N[i]["in_degree_stated"]} | {N[i]["in_degree_all"]} |')
R += ['', '### Top 15 by in-degree (all edges)', '', '| # | id | short name | cluster | read_status | stated | all |', '|---|---|---|---|---|---|---|']
for k, i in enumerate(tops('in_degree_all'), 1):
    R.append(f'| {k} | `{i}` | {short(i)} | {cl(i)} | {N[i]["read_status"]} | {N[i]["in_degree_stated"]} | {N[i]["in_degree_all"]} |')
R += ['', 'Ties at the cut-off are broken by in_degree_all, then by id.', '',
      '## Cross-cluster analysis', '',
      'Edge counts by cluster of the citing paper (rows) and the cited paper (columns), all edges (stated in parentheses).', '']
cols = CLUSTERS + ['no-note']
R.append('| citing \\ cited | ' + ' | '.join(c.split('-')[0] for c in cols) + ' |')
R.append('|---|' + '---|' * len(cols))
for a in cols:
    if not any(matrix[(a, b)] for b in cols):
        continue
    R.append(f'| {a} | ' + ' | '.join((f'{matrix[(a, b)]} ({matrix_st[(a, b)]})' if matrix[(a, b)] else '·') for b in cols) + ' |')
intra = sum(v for (a, b), v in matrix.items() if a == b)
R += ['', f'{intra} of {len(E)} edges ({100 * intra / len(E):.0f}%) stay within one cluster. Each cluster agent mostly recorded relations to papers in its own cluster, '
      'so the near-diagonal matrix is partly a by-product of how the notes were written.', '',
      '### Theory (D) vs empirical clusters (A1–A3, B, C)', '',
      f'- **D → empirical** (a theory paper relates itself to an empirical one): **{len(d2e)} edges**, '
      f'{sum(e["edge_source"] == "stated" for e in d2e)} stated.',
      f'- **empirical → D**: **{len(e2d)} edges**, {sum(e["edge_source"] == "stated" for e in e2d)} stated.',
      f'- Density: {dE_n} D–empirical edges over {dE_p} possible pairs = {dE_n / dE_p:.4f}, compared with '
      f'{dens_ee:.4f} for pairs in two *different* empirical clusters ({ee_n}/{ee_p}) and {dens_win:.4f} for pairs within the same empirical cluster '
      f'({win_n}/{win_p}; unordered pairs). Within D: {dS_n} edges among {size["D-theory"]} notes.', '',
      '| citing | cited | relation | source | context |', '|---|---|---|---|---|']
for e in d2e + e2d:
    R.append(erow(e))
R += ['',
      'Caveats on the cluster labels: several papers whose content is theory sit in empirical clusters because that is the cluster agent that '
      'handled them, e.g. the Serial Scaling Hypothesis `2507.12549` and Unrolled Flow Models `2610.09759` (cluster C), Svete & Sabharwal '
      '`2510.13117` (A1), and Saunshi et al. `2502.17416` (B). Of the D–empirical edges above, most have one of these theory-flavoured papers '
      f'at the "empirical" end, so D-to-*truly-empirical* contact is even thinner than the counts suggest ({n_theoryish} of the {len(d2e) + len(e2d)} edges involve one of these four). Cluster E (halting / latent reasoning) is '
      'excluded from both sides, as the question specifies.', '',
      '**Verdict on "theory and empirical LM papers barely cite each other": untestable with these data.** It is a claim about citations, '
      'and this graph contains no citations (0 reference-list edges). The proxy is *consistent* with it: only '
      f'{len(d2e) + len(e2d)} of {len(E)} relation edges ({100 * (len(d2e) + len(e2d)) / len(E):.0f}%) connect D with A1–A3/B/C, only '
      f'{sum(e["edge_source"] == "stated" for e in d2e + e2d)} of those are stated, and none of the stated ones links a theory paper to a mainstream empirical LM '
      f'(Huginn, Ouro, MDLM, LLaDA, TRM…). However, the proxy does **not** single out theory–empirical contact as unusually sparse: the D–empirical density ({dens_de:.4f}) is '
      f'{cmp_txt} the density between two different empirical clusters ({dens_ee:.4f}); both are roughly {dens_win / max(dens_de, dens_ee):.0f}× below within-cluster density ({dens_win:.4f}). '
      'So in these notes *every* cross-cluster boundary is thin, not specifically the theory/empirical one. '
      'The proxy is also biased in two ways: (a) agents mostly recorded within-cluster relations, and (b) the D notes are mostly ABSTRACT-level, and '
      'abstracts rarely name the empirical systems a theory paper cites. A stated relation in an abstract or README is not a citation, and a missing relation '
      'is not evidence of a missing citation. To test the claim, fetch the reference lists of the 13 D papers and of a sample of B/C/A papers '
      '(for example from proceedings PDFs) and count the actual citations in each direction.', '',
      '## Parsing problems and known limitations', '',
      f'- Relations are free text in several formats (inline lists, sub-bullets, bold headers, passive voice). The parser handles these, but direction '
      f'needed {n_override} manual overrides and {n_drop} mentions were dropped; a few relation labels were also set by hand (e.g. "contrasts with" a design → compares_to, not contradicts).',
      f'- {n_untag} targets carried no stated/inferred tag; they are labelled reviewer-inferred.',
      f'- {len(unres)} name mentions were left unresolved (see `unresolved.txt`): '
      + ', '.join(sorted({u[1] for u in unres})) + '.',
      '- Front-matter quirks: `liu2025-perfect-diffusion-tc0` and `deebert-acl2020` have commentary in their `id:` field (the filename was used); '
      'two notes have commentary after the cluster name (only the first token was used); one note is cluster C but says its primary home is probably D (kept as C).',
      '- Some relations mention ids with no note (e.g. TESS 2305.08379, GET 2401.08639, LaDiR 2510.04573). They appear as NO-NOTE nodes with unknown cluster.',
      '- Edge direction for symmetric relations ("parallel", "sibling", "consistent with") is a convention (later → earlier) and carries no citation meaning.',
      '- Scripts (not in the repo): `build_graph.py` and `build_maps.py` in the session scratchpad. Re-running them regenerates every file in `graph/`.', '',
      '## Map index', '', '| map | notes | shown | isolated (dropped) | cross-cluster neighbours shown | edges drawn | stated |', '|---|---|---|---|---|---|---|']
for c, m, cn, iso, ex, ne, st in summary_rows:
    R.append(f'| [{c}](maps/{c}.md) | {m} | {cn} | {iso} | {ex} | {ne} | {st} |')
R.append(f'| [overview](maps/overview.md) | – | {len(top_drawn)} | – | – | {len(oe)} | {oe_st} |')
R.append('')
open(os.path.join(G, 'README.md'), 'w', encoding='utf-8').write('\n'.join(R))
print('dot:', shutil.which('dot'))
for r in summary_rows: print(r)
print('overview', len(top_drawn), len(oe), oe_st, 'iso_top', iso_top)
print('d2e', len(d2e), 'e2d', len(e2d), dE_n, dE_p, ee_n, ee_p, dS_n, dS_p)
