#!/usr/bin/env python3
"""Build the lineage graph from notes/*.md Relations sections.

Writes graph/nodes.csv, graph/edges.csv, graph/unresolved.txt, graph/parse_log.txt
(pickles intermediate data to scratchpad for the map/README script).
"""
import csv, glob, json, os, re, sys
from collections import defaultdict

REPO = '/home/user/gpnn'
NOTES = os.path.join(REPO, 'notes')
OUT = os.path.join(REPO, 'graph')
SCRATCH = os.path.dirname(os.path.abspath(__file__))

ARXIV = re.compile(r'(?<![\d.])(\d{4})\.(\d{4,5})(?:v\d+)?(?![\d])')

# ---------------------------------------------------------------- nodes
def norm_status(s):
    s = s.strip().upper()
    for k in ['ABSTRACT+README', 'UNVERIFIED-ID', 'CITED-ONLY', 'PARTIAL', 'FULL', 'ABSTRACT']:
        if s.startswith(k):
            return k
    return 'UNKNOWN:' + s[:20]

def front_matter(text):
    m = re.match(r'\s*---\s*\n(.*?)\n---', text, re.S)
    fm = {}
    if not m:
        return fm
    for line in m.group(1).splitlines():
        mm = re.match(r'^([A-Za-z_]+)\s*:\s*(.*)$', line)
        if mm:
            fm[mm.group(1).strip().lower()] = mm.group(2).strip()
    return fm

def clean_title(t):
    t = t.strip()
    if t.startswith('"'):
        end = t.find('"', 1)
        if end > 0:
            rest = t[end + 1:].strip()
            t = t[1:end] + ((' ' + rest) if rest else '')
    return t.strip()

nodes = {}
problems = []
for f in sorted(glob.glob(os.path.join(NOTES, '*.md'))):
    nid = os.path.basename(f)[:-3]
    text = open(f, encoding='utf-8').read()
    fm = front_matter(text)
    if not fm:
        problems.append(f'{nid}: no front matter')
    fid = fm.get('id', '')
    if fid.split(' ')[0] != nid:
        problems.append(f'{nid}: front-matter id "{fid[:60]}" differs from filename; filename used')
    date = fm.get('date', '')
    y = re.search(r'(19|20)\d\d', date)
    year = y.group(0) if y else ''
    if not year:
        m = ARXIV.fullmatch(nid)
        if m:
            year = '20' + m.group(1)[:2]
    cl = fm.get('cluster', '').split(' ')[0]
    nodes[nid] = dict(id=nid, title=clean_title(fm.get('title', '')), year=year, cluster=cl,
                      read_status=norm_status(fm.get('read_status', '')), raw_status=fm.get('read_status', ''),
                      date=date, text=text)

# ---------------------------------------------------------------- aliases
ALIASES = {
    'ACT': '1603.08983', 'Adaptive Computation Time': '1603.08983', 'Graves 2016': '1603.08983',
    'Universal Transformer': '1807.03819', 'PonderNet': '2107.05407', 'CALM': '2207.07061',
    'Analog Bits': '2208.04202', 'Self-Conditioning': '2208.04202', 'self-conditioning': '2208.04202',
    'Rectified Flow': '2209.03003', 'rectified flow': '2209.03003',
    'stochastic interpolants': '2209.15571', 'CDCD': '2211.15089', 'RIN': '2212.11972',
    'SEDD': '2310.16834', 'MD4': '2406.04329', 'MDLM': '2406.07524', 'Coconut': '2412.06769',
    'Huginn': '2502.05171', 'LLaDA': '2502.09992', 'Block diffusion': '2503.09573', 'BD3-LM': '2503.09573',
    'MeanFlow': '2505.13447', 'Eso-LM': '2506.01928', 'Duo': '2506.10892', 'Mercury': '2506.17298',
    'HRM': '2506.21734', 'MoR': '2507.10524', 'Mixture-of-Recursions': '2507.10524',
    'Serial Scaling Hypothesis': '2507.12549', 'Seed Diffusion': '2508.02193', 'Dream': '2508.15487',
    'TRM': '2510.04871', 'SDAR': '2510.06303', 'Loopholing': '2510.19304', 'Ouro': '2510.25741',
    'LLaDA2.0': '2512.15745', 'Duo II': '2602.21185', 'FLM': '2602.16813', 'FMLM': '2602.16813',
    'CFM': '2602.12233', 'MetaState': '2603.01331', 'SCMDM': '2604.26985', 'Parcae': '2604.12946',
    'PTRM': '2605.19943', 'EqR': '2605.21488', 'LoopMDM': '2605.26106', 'CoFRe': '2605.31215',
    'R-MDM': '2606.18022', 'FReDA': '2606.08357', 'FRM': '2606.29150', 'SC-FMLM': '2607.00714',
    'FMLM*': '2607.00714', 'FMLM+': '2606.24773', 'DiffusionGemma': '2608.00146',
    'Looped Flows': '2609.11801', 'GSF': '2610.00497', 'Gumbel Straight Flow': '2610.00497',
    'ALoDLM': '2610.04198', 'LiFT': '2610.05538', 'Looped-DiT': '2609.40305',
    'Unrolled Flow Models': '2610.09759', 'Looped UDLM': '2610.30066', 'Lafa': '2610.28559',
    'aFMLM': '2610.42018', 'CSRR': '2611.32416', 'DRM': '2604.18839', 'MELT': '2605.07721',
    'Gemini Diffusion': 'gemini-diffusion', 'DeeBERT': 'deebert-acl2020',
    'depth-adaptive transformer': 'elbayad2020-depth-adaptive',
    'Khalil & Kundu': 'icml2026-khalil-inference-frontiers',
    'Svete & Sabharwal': '2510.13117', 'Feng et al.': '2502.09622', 'Nie et al.': '2410.18514',
    'Prabhudesai et al.': '2507.15857', 'Ni et al.': '2511.03276', 'Saunshi et al.': '2502.17416',
    'Kim et al.': '2502.06768', 'Jiang et al.': '2512.25014', 'von Rütte et al.': '2512.10858',
    'Merrill & Sabharwal': '2503.03961',
}
# names known to be ambiguous / without a note (logged, not resolved)
UNRESOLVABLE = {
    'UpLoop': 'ambiguous: 2610.25004 and 2610.41720 share the name',
    'DEQ': 'Deep Equilibrium Models (Bai et al. 2019): no note, no id given',
    'TESS': 'TESS (2305.08379) has no note; resolved only where the id is given',
    'ReMDM': 'no note, no id given', 'ReDi': 'no note, no id given (codebase)',
    'BeNice': 'Parcae "BeNice!" variant: not a separate paper', 'CNFs': 'generic concept',
    'looped transformers': 'generic concept',
}
ALIASES = {k: v for k, v in ALIASES.items() if v in nodes}
MULTI = {'Huginn/Ouro line': ['2502.05171', '2510.25741']}  # explicit two-paper family reference

# ---------------------------------------------------------------- relations text
def relations_text(text):
    m = re.search(r'^[ \t]*[-*]?[ \t]*\**[ \t]*Relations\**[ \t]*:?\**(.*?)(?=^[ \t]*[-*][ \t]*\**[ \t]*(Code|Weights|Links)|^#|\Z)',
                  text, re.M | re.S | re.I)
    return m.group(1).strip() if m else None

def split_clauses(rel):
    """split on newlines (bullets), ';' and sentence-ending '.' at paren depth 0"""
    out = []
    for line in re.split(r'\n\s*[-*]\s+', '\n' + rel):
        line = ' '.join(line.split())
        if not line:
            continue
        depth, buf = 0, ''
        i = 0
        while i < len(line):
            ch = line[i]
            if ch in '([':
                depth += 1
            elif ch in ')]':
                depth = max(0, depth - 1)
            if depth == 0 and ch == ';':
                out.append(buf.strip()); buf = ''; i += 1; continue
            if depth == 0 and ch == '.' and i + 1 < len(line) and line[i + 1] == ' ' \
                    and not re.search(r'(al|e\.g|i\.e|vs|v\d|\d)$', buf) and i + 2 < len(line) and (line[i + 2].isupper() or line[i + 2] in '[0123456789"'):
                out.append(buf.strip()); buf = ''; i += 1; continue
            buf += ch
            i += 1
        if buf.strip():
            out.append(buf.strip())
    return [c for c in out if c]

TAG_KW = re.compile(r'\b(inferred|reviewer|stated|README|snippet|snippets|cited|listing|unverified|MEMORY|author overlap|citation only|not read)\b', re.I)

def classify_tag(t):
    tl = t.lower()
    if 'inferred' in tl or 'memory' in tl or 'unverified' in tl or 'reviewer' in tl:
        return 'reviewer-inferred'
    if re.search(r'stated|readme|snippet|cited|listing|abstract', tl):
        return 'stated'
    return None

REVERSE_CUES = [
    (r'\b(extended|retested)(/retested)?\s+by\b', 'extends'),
    (r'\bcritiqued\s+by\b', 'contradicts'),
    (r'\bsuperseded\s+by\b', 'extends'),
    (r'\b(improved|scaled|generali[sz]ed)\b[^()]*?\bby\b', 'extends'),
    (r'\b(used|reused)\s+by\b', 'builds_on'),
    (r'\bcited\s+by\b', 'other'),
    (r'\banaly[sz]ed\b[^()]*?\bby\b', 'other'),
    (r'\bfollowed\s+by\b', 'extends'),
    (r'\b(basis|base)\s+(for|of)\b', 'builds_on'),
    (r'\b(precursor|ancestor|predecessor)\b', 'builds_on'),
    (r'\bmotivates\b', 'builds_on'),
    (r'\bteacher\s+for\b', 'builds_on'),
    (r'\bbaseline\s+(for|that)\b', 'compares_to'),
    (r'\bfeeds\b', 'builds_on'),
    (r'\bincluded in\b', 'compares_to'),
    (r'\bfollow-up\b(?!\s+of)', 'extends'),
]
FORWARD_CUES = [
    (r'\b(critiq\w*|challenges|contradicts|in tension|conflicts|undercuts|qualifies)', 'contradicts'),
    (r'\bcontrast', 'compares_to'),  # a contrast of designs is not a contradiction of results
    (r'\b(extends|simplifies|supersedes|scales|improves|refines|generali[sz]es|follow-up of|successor)', 'extends'),
    (r'\b(builds on|based on|uses|reuse|fork of|applies|stabilizes|theory for|block design from|codebase|derived)', 'builds_on'),
    (r'\b(compar\w*|baseline|retests|competitor|vs\b|against)', 'compares_to'),
]

def classify_relation(clause, reverse_rel=None):
    if reverse_rel:
        return reverse_rel
    for pat, rel in FORWARD_CUES:
        if re.search(pat, clause, re.I):
            return rel
    return 'other'

# ------------------------------------------------ manual overrides (after reading every clause)
# (note, target) -> 'reverse' | 'drop' | ('relation', rel)
OVERRIDES = {
    # subject-first sentences: "X builds on this / X cites it / X reuses ..." => X cites the note
    ('gemini-diffusion', '2608.00146'): 'reverse',
    ('2505.18948', '2510.13117'): 'reverse',
    ('2303.08797', '2406.07507'): 'reverse',
    ('2605.26106', '2610.30066'): 'reverse',  # "Looped UDLM 2610.30066 cites it"
    ('2604.21254', '2604.21106'): 'reverse',  # "2604.21106 v2 finds hyperconnections ..."
    ('2607.16051', '2610.25004'): 'reverse',  # "UpLoop 2610.25004 says it breaks ..."
    ('2410.18514', '2507.15857'): 'reverse',  # "cited as 16x by Prabhudesai et al."
    ('2410.18514', '2510.06303'): 'reverse',  # "SDAR likewise says ..."
    ('2506.10892', '2608.00146'): 'reverse',  # "uniform noise later used by DiffusionGemma"
    ('2506.10892', '2602.15014'): 'reverse',  # "and scaled in 2602.15014"
    ('2402.04997', '2412.03487'): 'reverse',  # generalised by
    ('2402.04997', '2604.09784'): 'drop',     # author overlap only, not a relation between papers
    ('2605.20670', '2510.25741'): 'drop',     # author overlap only ([MEMORY])
    ('2605.07820', '2610.09759'): 'drop',     # author overlap only
    ('2605.07820', '2610.09416'): 'drop',     # author overlap only
    ('2410.18514', '2502.09992'): 'drop',     # same first author only
    ('2603.01331', '2609.16372'): 'reverse',  # "described as concurrent ... by Register Tokens 2609.16372"
    ('2609.33947', '2611.02666'): 'reverse',  # "cited by 2611.02666"
    ('2605.11125', '2610.27641'): 'reverse',  # "BCT 2610.27641 reuses its checkpoints"
    ('2507.15857', '2510.04071'): ('relation', 'contradicts'),  # "a partial challenge"
    ('2210.02747', '2407.15595'): 'reverse',  # generalised to discrete by
    ('2210.02747', '2412.03487'): 'reverse',
    ('2210.02747', '2602.16813'): 'reverse',  # "continuous-FM basis of FLM"
    ('2209.15571', '2606.27617'): 'reverse',  # "MLFM 2606.27617 uses ..."
    ('2209.15571', '2406.07507'): 'reverse',  # "basis for flow-map matching"
    ('2209.03003', '2610.00497'): 'reverse',  # "reused by Gumbel Straight Flow"
    ('2209.03003', '2403.16995'): 'reverse',  # "LF ... applies it to text"
    ('2211.15089', '2305.08379'): 'reverse',  # "self-conditioning idea reused in TESS"
    ('2211.15089', '2604.26985'): 'reverse',
    ('2212.11972', '2510.19304'): 'reverse',  # precursor of ...
    ('2502.06768', '2606.23567'): 'reverse',  # follow-up "Scheduling Thoughts"
    ('2502.06768', 'icml2026-khalil-inference-frontiers'): ('relation', 'other'),
    ('2502.09622', '2512.25014'): ('relation', 'other'),
    ('2508.15487', 'icml2026-khalil-inference-frontiers'): 'reverse',  # "Used as diffusion baseline by"
    ('2502.09992', '2512.15745'): 'reverse',  # "LLaDA2.0 is from inclusionAI": LLaDA2.0 builds on LLaDA
    ('2510.13117', '2604.26985'): 'reverse',  # "motivates carried latent state/self-conditioning [2604.26985]"
    ('2510.19304', '2610.30068'): 'reverse',  # "extended by 2610.30068"
    ('2602.12233', '2605.07820'): 'reverse',  # "scaled by"
    ('2604.11748', '2608.22244'): 'reverse',  # "improved at few steps by"
    ('2605.10938', '2607.00714'): 'reverse',  # "teacher for"
    ('2605.10938', '2608.22244'): 'reverse',  # "improved by"
    ('2605.21488', '2606.29150'): 'reverse',  # "Baseline for 2606.29150 (stated there)"
    ('2605.26733', '2610.06833'): 'reverse',  # "cited by 2610.06833"
    ('2610.25004', '2610.00673'): 'reverse',  # "cited by 2610.00673"
    ('2412.06769', '2509.25239'): 'reverse',  # "latent-thought side in 2509.25239"
    ('2412.06769', '2511.21581'): 'reverse',  # "halting of latent thought is learned in"
    ('2310.07923', '2503.03961'): 'reverse',  # "Baseline that 2503.03961 compares against"
    ('2310.07923', '2505.19245'): 'reverse',  # "CoT side of the separations in ..."
    ('2310.07923', '2509.25239'): 'reverse',
    ('2310.07923', '2605.30757'): 'reverse',
    ('2310.07923', '2610.25998'): 'reverse',
    ('2502.09992', '2406.07524'): ('relation', 'builds_on'),
    ('2510.04871', 'arcprize-hrm-analysis'): None,  # placeholder: no-op
    ('arcprize-hrm-analysis', '2510.04871'): 'reverse',  # "Cited by 2510.04871 as motivation"
    ('2510.00355', '2601.10679'): 'reverse',  # "Cited by 2601.10679"
    ('2502.05171', '2511.07384'): 'reverse',  # "code is reused by"
    ('2502.05171', '2610.23036'): 'reverse',  # "is the Huginn-style arm of 2610.23036"
    ('2511.07384', '2608.11233'): 'reverse',  # "extended by"
    ('2207.07061', '2507.10524'): 'reverse',  # "Motivates MoR"
    ('1603.08983', '1807.03819'): 'reverse',  # "Used by the Universal Transformer"
    ('1603.08983', '2107.05407'): 'reverse',  # "Ancestor of PonderNet"
    ('2505.12514', '2509.23365'): 'reverse',  # "Follow-up on training dynamics: 2509.23365"
    ('2412.06769', '2505.12514'): 'reverse',  # "Analysed theoretically by 2505.12514"
    ('liu2025-perfect-diffusion-tc0', '2507.12549'): 'reverse',  # precursor/companion of
    ('2506.01928', '2602.15014'): 'reverse',  # "included in scaling study 2602.15014"
    ('2602.21185', '2602.15014'): 'reverse',  # "feeds 2602.15014 scaling study"
    ('2602.16813', '2606.24773'): 'reverse',
    ('2602.16813', '2607.00714'): 'reverse',
    ('2602.16813', '2610.42018'): 'reverse',
    ('2602.16813', '2610.28559'): 'reverse',
    ('2406.07524', '2503.09573'): 'reverse',  # basis for ...
    ('2406.07524', '2506.10892'): 'reverse',
    ('2406.07524', '2506.01928'): 'reverse',
    ('2406.07507', '2505.18825'): 'reverse',  # followed by / used by
    ('2406.07507', '2602.16813'): 'reverse',
    ('2406.07507', '2604.09784'): 'reverse',
    ('2503.09573', '2510.06303'): 'reverse',  # "block design reappears in"
    ('2503.09573', '2512.15745'): 'reverse',
    ('2503.09573', '2508.02193'): 'reverse',
    ('2503.09573', '2608.00146'): 'reverse',
    ('2510.04871', '2609.11801'): 'reverse',  # "Base for ..."
    ('2510.25741', '2610.00673'): 'reverse',
    ('2506.21734', '2510.04871'): 'reverse',
    ('2208.04202', '2212.11972'): 'reverse',
    ('2208.04202', '2510.19304'): 'reverse',
    ('2208.04202', '2606.29150'): 'reverse',
    ('2208.04202', '2607.00714'): 'reverse',
    ('2212.11972', '2611.32416'): 'reverse',
    ('2212.11972', '2609.11801'): 'reverse',
    ('2301.13196', '2311.12424'): 'reverse',
    ('2311.12424', '2409.15647'): 'reverse',
    ('2310.16834', '2406.07524'): 'reverse',
    ('2310.16834', '2406.04329'): 'reverse',
    ('2404.02258', '2507.10524'): 'reverse',
    ('2410.20672', '2507.10524'): 'reverse',
    ('2505.20674', '2603.02023'): None,
    ('2107.05407', '2511.21581'): None,
    ('1807.03819', '2502.05171'): 'reverse',  # "ancestor of all weight-tied LM work"
    ('1807.03819', '2510.25741'): 'reverse',
    ('1807.03819', '2507.10524'): 'reverse',
    ('2210.12867', '2401.08639'): 'reverse',  # follow-up GET
    ('2503.03961', '2310.07923'): ('relation', 'extends'),
    ('2601.10679', '2605.19943'): ('relation', 'other'),
    ('iclr26-trm-attractor-landscape', '2605.19943'): 'reverse',  # "motivates"
    ('iclr26-trm-attractor-landscape', '2605.21488'): 'reverse',
}


OVERRIDES.update({
    ('2407.15595', '2602.16813'): 'drop',      # "FMLM" here only qualifies FMLM* (2607.00714)
    ('2407.15595', '2607.00714'): ('reverse', 'compares_to'),  # FMLM* README uses "DFM" baselines (ambiguous)
    ('2502.06768', 'icml2026-khalil-inference-frontiers'): ('reverse', 'other'),
    ('2410.18514', '2507.15857'): ('reverse', 'other'),
    ('2410.18514', '2510.06303'): ('reverse', 'other'),
    ('2502.09992', '2512.15745'): 'drop',      # "is from inclusionAI": affiliation, not a relation
    ('2604.21254', '2604.21106'): ('reverse', 'other'),
    ('2604.26985', '2208.04202'): 'drop',      # "self-conditioning" here is in the PreDiff-LM aside
    ('2604.26985', '2607.25157'): 'drop',      # "also seen in the same search"
    ('2604.26985', '2603.02230'): 'drop',      # "(citation only)" search hit
    ('2607.10128', '2611.08977'): 'drop',      # "appeared in the same search (citation only)"
    ('2602.23225', '2601.15593'): ('relation', 'other'),
    ('2602.23225', '2510.09544'): ('relation', 'other'),
    ('2605.19943', '2506.21734'): 'drop',      # "Augmented HRM" describes 2601.10679, not a PTRM relation
    ('2605.31215', '2606.18022'): 'drop',      # author overlap only
    ('2606.18022', '2605.31215'): 'drop',      # author overlap only
    ('2606.18022', '2605.26106'): ('relation', 'compares_to'),
    ('2608.22244', '2208.04202'): 'drop',      # concept mention inside a clause about 2607.00714
    ('2610.25004', '2610.41720'): 'drop',      # "not the same paper" disambiguation
    ('2610.41720', '2610.25004'): 'drop',
    ('2506.17298', '2508.02193'): ('reverse', 'compares_to'),  # Seed claims to beat Mercury
    ('2507.15857', '2510.04071'): ('reverse', 'contradicts'),
    ('2605.26106', '2610.30066'): ('reverse', 'compares_to'),
    ('2610.30066', '2605.26106'): ('relation', 'compares_to'),
    ('2512.10858', '2406.07524'): ('relation', 'contradicts'),  # contrasts with the "masked is best" view
    ('2512.10858', '2502.09992'): ('relation', 'contradicts'),
    ('2512.25014', '2507.12549'): ('relation', 'contradicts'),  # results point the other way  # companion paper attributes effect elsewhere
})

# names that appear in prose without an id: resolve via ALIASES where unambiguous
NAME_RE = re.compile(r'(?<![\w-])(' + '|'.join(sorted((re.escape(k) for k in list(ALIASES) + list(UNRESOLVABLE) + list(MULTI)), key=len, reverse=True)) + r')(?![\w-])')

def canon(m):
    a, b = m.group(1), m.group(2)
    return f'{a}.{b}'

edges_raw = []
unresolved = []
parse_log = []
for nid, n in nodes.items():
    rel = relations_text(n['text'])
    if rel is None:
        problems.append(f'{nid}: no Relations section found'); continue
    n['relations_raw'] = rel
    for clause in split_clauses(rel):
        # collect parenthetical groups
        parens = []
        depth, start = 0, None
        for i, ch in enumerate(clause):
            if ch == '(':
                if depth == 0: start = i
                depth += 1
            elif ch == ')' and depth:
                depth -= 1
                if depth == 0: parens.append((start, i + 1, clause[start:i + 1]))
        tags = [(s, e, classify_tag(t)) for s, e, t in parens if TAG_KW.search(t) and classify_tag(t)]
        def in_tag(pos):
            return any(s <= pos < e for s, e, _ in tags)
        targets = []  # (pos, id, how)
        for m in ARXIV.finditer(clause):
            targets.append((m.start(), canon(m), 'id'))
        for m in re.finditer(r'\[?\b(' + '|'.join(re.escape(k) for k in nodes if not ARXIV.fullmatch(k)) + r')\b\]?', clause):
            targets.append((m.start(1), m.group(1), 'slug'))
        id_positions = [p for p, _, _ in targets]
        for m in NAME_RE.finditer(clause):
            name = m.group(1)
            # skip names that sit next to an explicit id (e.g. "MDLM [2406.07524]", "2510.04871 TRM")
            after = clause[m.end():m.end() + 40]
            before = clause[max(0, m.start() - 14):m.start()]
            nxt = re.match(r'[^,;]*?(\d{4}\.\d{4,5}|' + '|'.join(re.escape(k) for k in nodes if not ARXIV.fullmatch(k)) + r')', after)
            if nxt and not re.search(r'\b(and|or)\b', after[:nxt.start(1)]) and nxt.start(1) < 30:
                continue
            if ARXIV.search(before) or re.search(r'(gemini-diffusion|deebert-acl2020)\s*\]?\s*$', before):
                continue
            if 'by' == clause[max(0, m.start()-3):m.start()-1] and False:
                pass
            if name in UNRESOLVABLE:
                unresolved.append((nid, name, UNRESOLVABLE[name], clause[:120]))
                continue
            if name in MULTI:
                for j, t in enumerate(MULTI[name]):
                    targets.append((m.start() + j, t, 'name:' + name))
                continue
            targets.append((m.start(), ALIASES[name], 'name:' + name))
        # drop ids inside tag parentheses (they name the *source* of the statement) unless sole target
        non_tag = [t for t in targets if not in_tag(t[0])]
        if non_tag:
            targets = non_tag
        targets.sort()
        # reverse cue: a passive/precursor cue that precedes the first target
        rev_rel = None
        if targets:
            head = clause[:targets[0][0]]
            for pat, r in REVERSE_CUES:
                if re.search(pat, head, re.I):
                    rev_rel = r; break
        relation = classify_relation(clause[:targets[0][0]] if targets else clause, rev_rel) if targets else None
        if relation == 'other' and targets:
            relation = classify_relation(clause, None)
        seen_ids = set()
        for pos, tid, how in targets:
            if tid == nid or tid in seen_ids:
                continue
            seen_ids.add(tid)
            # tag: first tag ending after pos; else the last tag before pos; else untagged
            later = [t for t in tags if t[1] > pos]
            earlier = [t for t in tags if t[1] <= pos]
            if later:
                src = later[0][2]
            elif earlier:
                src = earlier[-1][2]
            else:
                src = None
            edges_raw.append(dict(note=nid, target=tid, how=how, clause=clause, relation=relation,
                                  reverse=bool(rev_rel), tag=src))

# apply overrides and build edges
edges = []
for e in edges_raw:
    key = (e['note'], e['target'])
    ov = OVERRIDES.get(key)
    citing, cited = e['note'], e['target']
    rev = e['reverse']
    rel = e['relation']
    if ov == 'drop':
        parse_log.append(f"DROP {key}: {e['clause'][:100]}"); continue
    if ov == 'reverse':
        if not rev:
            parse_log.append(f"OVERRIDE reverse {key}: {e['clause'][:100]}")
        rev = True
        # recompute relation from reverse cue semantics if parser saw it as forward
        if not e['reverse']:
            rel = {'contradicts': 'contradicts'}.get(rel, rel if rel in ('extends', 'builds_on', 'compares_to') else 'builds_on')
    elif isinstance(ov, tuple) and ov[0] == 'reverse':
        if not rev:
            parse_log.append(f"OVERRIDE reverse {key}: {e['clause'][:100]}")
        rev = True; rel = ov[1]
    elif isinstance(ov, tuple):
        rel = ov[1]
    if rev:
        citing, cited = cited, citing
    src = e['tag']
    if src is None:
        src = 'reviewer-inferred'
        parse_log.append(f"UNTAGGED -> reviewer-inferred {key}: {e['clause'][:100]}")
    snippet = e['clause']
    if len(snippet) > 160:
        # centre on the target mention
        i = snippet.find(e['target'] if e['how'] != 'id' or True else '')
        i = max(0, i - 70)
        snippet = ('...' if i else '') + snippet[i:i + 150] + '...'
    edges.append(dict(citing_id=citing, cited_id=cited, relation=rel, edge_source=src,
                      context_snippet=snippet, from_note=e['note'], how=e['how']))

# reference-list edges: only the FULL note could contribute; check whether it parsed a reference list
full = [n for n in nodes.values() if n['read_status'] in ('FULL', 'PARTIAL')]
for n in full:
    has_refs = bool(re.search(r'^#+\s*References|^- \*\*References', n['text'], re.M | re.I))
    parse_log.append(f"FULL/PARTIAL note {n['id']}: parsed reference list present = {has_refs}")
    if not has_refs:
        # the bracketed citations in the note ([LY24], [HMP+93]) are author-year keys, not resolvable ids
        keys = sorted(set(re.findall(r'\[([A-Z]{1,4}\+?\d{2})\]', n['text'])))
        parse_log.append(f"  bracket citation keys seen (not resolvable to ids, no edges made): {keys}")

# orient every edge later -> earlier (a paper cannot cite a later one); concurrent (<=1 month) left as parsed
def _ym(nid):
    n = nodes.get(nid)
    if n:
        m = re.search(r'(20\d\d)-(\d\d)', n['date'])
        if m: return int(m.group(1)) * 12 + int(m.group(2))
        m = re.search(r'(19|20)\d\d', n['date'])
        if m: return int(m.group(0)) * 12 + 6
    m = ARXIV.fullmatch(nid)
    if m:
        return (2000 + int(m.group(1)[:2])) * 12 + int(m.group(1)[2:])
    return None
for e in edges:
    a, b = _ym(e['citing_id']), _ym(e['cited_id'])
    if a and b and a < b - 1:
        parse_log.append(f"CHRONO flip {e['citing_id']}->{e['cited_id']} ({e['relation']}, {e['edge_source']}): "
                         f"citing is {b-a} months older; reoriented {e['cited_id']}->{e['citing_id']}")
        e['citing_id'], e['cited_id'] = e['cited_id'], e['citing_id']
SRC_RANK = {'reference-list': 0, 'stated': 1, 'reviewer-inferred': 2}
def _better(x, y):  # is x a better representative than y?
    return (SRC_RANK[x['edge_source']], x['relation'] == 'other') < (SRC_RANK[y['edge_source']], y['relation'] == 'other')
_um = {}
for e in edges:
    k = frozenset((e['citing_id'], e['cited_id']))
    if k in _um:
        m = _um[k]
        sup = m.setdefault('support2', {m['from_note']}) | {e['from_note']}
        if (m['citing_id'], m['cited_id']) != (e['citing_id'], e['cited_id']):
            parse_log.append(f"RECIPROCAL merged {m['citing_id']}<->{m['cited_id']}")
        if _better(e, m):
            _um[k] = e
        _um[k]['support2'] = sup
    else:
        e['support2'] = {e['from_note']}
        _um[k] = e
edges = list(_um.values())
# dedupe by (citing, cited): prefer stated, keep the first such row; record how many notes supported it
merged = {}
for e in edges:
    k = (e['citing_id'], e['cited_id'])
    if k not in merged:
        e['support'] = {e['from_note']}
        merged[k] = e
    else:
        m = merged[k]
        m['support'].add(e['from_note'])
        if m['edge_source'] != 'stated' and e['edge_source'] == 'stated':
            e['support'] = m['support']
            merged[k] = e
        elif m['relation'] == 'other' and e['relation'] != 'other' and e['edge_source'] == m['edge_source']:
            e['support'] = m['support']; merged[k] = e
final_edges = sorted(merged.values(), key=lambda e: (e['citing_id'], e['cited_id']))

# chronology sanity check: citing paper dated well before cited paper
def ym(nid):
    n = nodes.get(nid)
    if n:
        m = re.search(r'(20\d\d)-(\d\d)', n['date'])
        if m: return int(m.group(1)) * 12 + int(m.group(2))
    m = ARXIV.fullmatch(nid)
    if m:
        return (2000 + int(m.group(1)[:2])) * 12 + int(m.group(1)[2:])
    return None
chron = []
for e in final_edges:
    a, b = ym(e['citing_id']), ym(e['cited_id'])
    if a and b and a < b - 1:
        chron.append(f"{e['citing_id']} -> {e['cited_id']} ({e['relation']}, {e['edge_source']}): citing is {b-a} months older")

# node rows
all_ids = set(nodes)
for e in final_edges:
    all_ids.add(e['citing_id']); all_ids.add(e['cited_id'])
indeg_all = defaultdict(set); indeg_st = defaultdict(set)
for e in final_edges:
    indeg_all[e['cited_id']].add(e['citing_id'])
    if e['edge_source'] in ('stated', 'reference-list'):
        indeg_st[e['cited_id']].add(e['citing_id'])

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'nodes.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh)
    w.writerow(['id', 'title', 'year', 'cluster', 'read_status', 'in_degree_stated', 'in_degree_all'])
    for i in sorted(all_ids):
        n = nodes.get(i)
        if n:
            w.writerow([i, n['title'], n['year'], n['cluster'], n['read_status'], len(indeg_st[i]), len(indeg_all[i])])
        else:
            m = ARXIV.fullmatch(i)
            w.writerow([i, '', ('20' + m.group(1)[:2]) if m else '', '', 'NO-NOTE', len(indeg_st[i]), len(indeg_all[i])])
with open(os.path.join(OUT, 'edges.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
    w.writerow(['citing_id', 'cited_id', 'relation', 'edge_source', 'context_snippet'])
    for e in final_edges:
        w.writerow([e['citing_id'], e['cited_id'], e['relation'], e['edge_source'], e['context_snippet']])
with open(os.path.join(OUT, 'unresolved.txt'), 'w', encoding='utf-8') as fh:
    fh.write('# Names mentioned in Relations sections that were NOT mapped to an id\n')
    fh.write('# format: note_id <TAB> name <TAB> reason <TAB> clause (truncated)\n')
    for u in sorted(set(unresolved)):
        fh.write('\t'.join(u) + '\n')

json.dump(dict(
    nodes={k: {kk: vv for kk, vv in v.items() if kk not in ('text',)} for k, v in nodes.items()},
    edges=[{k: (sorted(v) if isinstance(v, set) else v) for k, v in e.items()} for e in final_edges],
    raw_count=len(edges_raw), problems=problems, parse_log=parse_log, chron=chron,
    unresolved=sorted(set(unresolved)),
), open(os.path.join(SCRATCH, 'graph.json'), 'w'), indent=1)
print('notes', len(nodes), 'raw', len(edges_raw), 'edges', len(final_edges), 'nodes', len(all_ids))
print('problems', *problems, sep='\n  ')
print('chron', *chron, sep='\n  ')
