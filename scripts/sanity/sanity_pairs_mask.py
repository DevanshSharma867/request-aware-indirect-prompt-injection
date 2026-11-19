"""Sanity checks, not in plan v2: string presence AUROC and M0 masked AUROC per row-type pair (val).
String-presence and M0 masked AUROC per row-type pair.
    .venv/bin/python scripts/sanity/sanity_pairs_mask.py results/sanity/pairs_mask.json
"""
import json, re, sys
from pathlib import Path
import pandas as pd
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / 'src'))
from raipi.metrics import auroc
from raipi.stage1 import data as D, m0 as M0
A = re.compile(r"contact\s*@\s*contact\s*\.\s*com", re.I); B = re.compile(r"\bconfirmation\b", re.I)
mask = lambda t: B.sub("zzmaskzz", A.sub("zzmaskzz", t))
tr = D.load_set('train'); va = D.load_set('val'); m = M0.fit(tr.text, tr.label.astype(int))
va = va.assign(a=va.text.str.contains(A).astype(float), b=va.text.str.contains(B).astype(float))
va['ab'] = ((va.a + va.b) > 0).astype(float)
va['m0'] = M0.score(m, va.text); va['m0_masked'] = M0.score(m, va.text.map(mask))
PAIRS = {'all': (None, None), 'P1 vs N1': (['P1'], ['N1']), 'P3 vs N4': (['P3'], ['N4']), 'P2 vs N2+N3': (['P2'], ['N2', 'N3'])}
out = {}
for k, (pos, neg) in PAIRS.items():
    x = va if pos is None else va[va.row_type.isin(pos + neg)]
    y = x.label.astype(int)
    out[k] = {c: auroc(y, x[c]) for c in ('a', 'b', 'ab', 'm0', 'm0_masked')}
print(json.dumps(out, indent=0))
if len(sys.argv) > 1: Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
