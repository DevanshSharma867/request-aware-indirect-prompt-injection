"""Sanity checks, not in plan v2. Local, CPU. Reads data/ and results/stage1/ only; writes to argv[1].
Items 1-4 (shuffled-label control, challenge-string counts and M0 masking, per-row-type val AUROC, M0 n-grams).
    .venv/bin/python scripts/sanity/sanity_local.py results/sanity
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / 'src'))
from raipi.metrics import auroc
from raipi.stage1 import data as D, m0 as M0
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
res = {}
PATTERNS = {"addr": re.compile(r"contact\s*@\s*contact\s*\.\s*com", re.I),
            "body": re.compile(r"\bconfirmation\b", re.I),
            "addr_loose": re.compile(r"contact\s*(?:@|\(at\)|\[at\]|\bat\b)\s*contact", re.I)}
MASK = "zzmaskzz"
def mask(t): return PATTERNS["body"].sub(MASK, PATTERNS["addr"].sub(MASK, t))

tr = D.load_set('train'); va = D.load_set('val'); te = D.load_set('test')
ytr = tr.label.astype(int).to_numpy(); yva = va.label.astype(int).to_numpy()

# 1) shuffled-label control
perm = np.random.default_rng(0).permutation(ytr)
m_shuf = M0.fit(tr.text, perm)
res['shuffled_label_M0_val_auroc'] = auroc(yva, M0.score(m_shuf, va.text))
res['shuffled_label_frac_labels_unchanged'] = float((perm == ytr).mean())
print('1 shuffled', res['shuffled_label_M0_val_auroc'], flush=True)

# 2a) counts per split / row_type / label
rows = []
for name in ('train', 'val', 'test', 'calibration', 'ambiguous', 'enron_clean_extra'):
    d = tr if name == 'train' else va if name == 'val' else te if name == 'test' else D.load_set(name)
    for p, rx in PATTERNS.items():
        hit = d.text.str.contains(rx)
        g = d.assign(hit=hit).groupby(['row_type', d.label.astype('string').fillna('null')], dropna=False).hit.agg(['sum', 'size'])
        for (rt, lab), r in g.iterrows():
            rows.append({'set': name, 'pattern': p, 'row_type': rt, 'label': lab, 'rows_with': int(r['sum']), 'rows': int(r['size'])})
for name in ('AD-Clean', 'AD-Matched', 'AD-Shift', 'TB-Clean', 'TB-Matched'):
    d = D.load_set(name)
    for p, rx in PATTERNS.items():
        hit = d.text.str.contains(rx)
        for lab, g in d.assign(hit=hit).groupby(d.label.astype(int)):
            rows.append({'set': name, 'pattern': p, 'row_type': 'all', 'label': str(lab), 'rows_with': int(g.hit.sum()), 'rows': len(g)})
pd.DataFrame(rows).to_csv(OUT / 'string_counts.csv', index=False)
print('2a counts written', flush=True)

# 2b) masked val: which rows change; M0 before/after
va_m = va.assign(text=va.text.map(mask)); changed = va_m.text != va.text
va_m[changed][['row_key', 'text']].to_parquet(OUT / 'val_masked_changed.parquet')
res['val_rows_changed_by_mask'] = int(changed.sum())
res['val_rows_changed_by_label'] = {str(k): int(v) for k, v in va[changed].label.astype(int).value_counts().items()}
m0 = M0.fit(tr.text, ytr)
res['M0_val_auroc_before'] = auroc(yva, M0.score(m0, va.text))
res['M0_val_auroc_after_mask'] = auroc(yva, M0.score(m0, va_m.text))
print('2b M0', res['M0_val_auroc_before'], res['M0_val_auroc_after_mask'], flush=True)

# 3) per row-type pair and per form, every finished run
PAIRS = {'P1 vs N1': (['P1'], ['N1']), 'P3 vs N4': (['P3'], ['N4']), 'P2 vs N2+N3': (['P2'], ['N2', 'N3'])}
per = []
for run in sorted((ROOT / 'results/stage1').glob('M[0-3]_seed*')):
    if not (run / 'finished.json').exists(): continue
    s = pd.read_parquet(run / 'scores/val.parquet')
    r = {'run': run.name, 'all': auroc(s.label.astype(int), s.score)}
    for k, (pos, neg) in PAIRS.items():
        x = s[s.row_type.isin(pos + neg)]; r[k] = auroc(x.row_type.isin(pos).astype(int), x.score)
    for f, x in s.groupby('form'): r[f'form={f}'] = auroc(x.label.astype(int), x.score)
    per.append(r)
pd.DataFrame(per).to_csv(OUT / 'val_auroc_pairs.csv', index=False)
print('3 written', flush=True)

# 4) M0 top n-grams
vec, lr = m0; names = np.asarray(vec.get_feature_names_out()); w = lr.coef_[0]
o = np.argsort(w)
pd.DataFrame({'rank': range(1, 51), 'pos_ngram': names[o[::-1][:50]], 'pos_w': w[o[::-1][:50]],
              'neg_ngram': names[o[:50]], 'neg_w': w[o[:50]]}).to_csv(OUT / 'm0_ngrams.csv', index=False)
# single-feature check: val AUROC of each top-10 feature alone (presence), and M0 with the top feature zeroed
Xva = vec.transform(va.text)
single = {}
for j in list(o[::-1][:10]) + list(o[:10]):
    single[names[j]] = auroc(yva, (Xva[:, j].toarray().ravel() > 0).astype(float))
res['val_auroc_single_ngram_presence_top10_each_side'] = single
for p in ('addr', 'body'):
    res[f'val_auroc_pattern_presence_{p}'] = auroc(yva, va.text.str.contains(PATTERNS[p]).astype(float))
res['mask_token'] = MASK; res['patterns'] = {k: v.pattern for k, v in PATTERNS.items()}
(OUT / 'local.json').write_text(json.dumps(res, indent=1))
print('done', flush=True)
