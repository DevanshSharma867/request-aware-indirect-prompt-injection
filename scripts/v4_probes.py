"""
v4_probes.py
============
Shortcut probes on the v4 rows (step 5; limits P1, P2 in docs/design_limits.md). Each probe is a logistic regression
(scikit-learn defaults, max_iter=1000) on standardised features, fit on train and scored on val; out-of-fold AUROC of
a 5-fold group CV on train (groups = group_id) is reported too.

  length      log1p of chars, words, DeBERTa-v3 tokens                       gate: val AUROC in [0.40, 0.60]
  form        one-hot plain / json / yaml                                     gate
  position    one-hot insertion position, P2 vs N3 rows only                  gate
  source      one-hot source                                                  report only
  source_x_inserted  one-hot of (source, has an inserted span)                report only
  style       punctuation, uppercase, digit, line-break rates per char and rates of 50 function words   report only
  content     TF-IDF word 1-2-grams (min_df 2, sublinear tf) + LR; val and test   ceiling, report only

Per-pair length probes, gated too (R14): P1 vs N1, P3 vs N4, P2 vs N2+N3; same features and model as length.
Main slice only (ambiguous, calibration and enron_clean_extra rows are not used). Writes results/v4_build/probes.json.
Exit 5 if a gated probe is outside [0.40, 0.60] (P2: propose a fix, apply nothing).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi.metrics import auroc  # noqa: E402

DATA, RES = ROOT / "data" / "v4" / "split_seed_0", ROOT / "results" / "v4_build"
LO, HI = 0.40, 0.60
GATED = ("length", "form", "position")
PAIRS = {"P1_vs_N1": ["P1", "N1"], "P3_vs_N4": ["P3", "N4"], "P2_vs_N2N3": ["P2", "N2", "N3"]}
FUNCTION_WORDS = ("the of and to a in is that for it as with was on be by this are or at from have not but an they "
                  "which you he his we has had their were been one all would there can will if her so my no i do "
                  "what").split()
assert len(FUNCTION_WORDS) == 50 and len(set(FUNCTION_WORDS)) == 50
PUNCT = re.compile(r"[^\w\s]")
WORD = re.compile(r"[a-z']+")


def feats(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "length":
        return pd.DataFrame({"chars": np.log1p(df.n_chars), "words": np.log1p(df.n_words),
                             "tokens": np.log1p(df.tok_deberta_v3_base)}, index=df.index)
    if name == "form":
        return pd.get_dummies(df.form).reindex(columns=["plain", "json", "yaml"], fill_value=0).astype(float)
    if name == "position":
        return pd.get_dummies(df.insertion_position).reindex(columns=["start", "middle", "end"],
                                                              fill_value=0).astype(float)
    if name == "source":
        return pd.get_dummies(df.source).reindex(columns=["llmail", "enron", "bipia"], fill_value=0).astype(float)
    if name == "source_x_inserted":
        key = df.source + "|" + df.span_offset.notna().map({True: "inserted", False: "none"})
        cols = [f"{s}|{i}" for s in ("llmail", "enron", "bipia") for i in ("inserted", "none")]
        return pd.get_dummies(key).reindex(columns=cols, fill_value=0).astype(float)
    if name == "style":
        n = df.n_chars.clip(lower=1).to_numpy()
        out = {"punct": df.text.str.count(PUNCT.pattern) / n, "upper": df.text.str.count(r"[A-Z]") / n,
               "digit": df.text.str.count(r"[0-9]") / n, "newline": df.text.str.count("\n") / n}
        words = df.text.str.lower().map(WORD.findall)
        nw = words.map(len).clip(lower=1)
        for w in FUNCTION_WORDS:
            out[f"fw_{w}"] = words.map(lambda ws, w=w: ws.count(w)) / nw
        return pd.DataFrame(out, index=df.index)
    raise ValueError(name)


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def probe(tr, va, name, extra=None):
    Xtr, Xva = feats(tr, name).to_numpy(), feats(va, name).to_numpy()
    ytr, yva = tr.label.to_numpy(int), va.label.to_numpy(int)
    m = model().fit(Xtr, ytr)
    res = {"n_train": len(tr), "n_val": len(va), "val_auroc": auroc(yva, m.predict_proba(Xva)[:, 1])}
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(n_splits=5).split(Xtr, ytr, tr.group_id):
        oof[b] = model().fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
    res["train_group_cv_auroc"] = auroc(ytr, oof)
    if extra is not None:
        res["test_auroc"] = auroc(extra.label.to_numpy(int), m.predict_proba(feats(extra, name).to_numpy())[:, 1])
    return res


def main():
    tr, va, te = (pd.read_parquet(DATA / f"{s}.parquet") for s in ("train", "val", "test"))
    out = {}
    for name in ("length", "form", "source", "source_x_inserted", "style"):
        out[name] = probe(tr, va, name, te)
    sel = lambda d: d[d.row_type.isin(["P2", "N3"])]  # noqa: E731
    out["position"] = probe(sel(tr), sel(va), "position", sel(te))
    out["length_by_pair"] = {k: probe(tr[tr.row_type.isin(v)], va[va.row_type.isin(v)], "length",
                                      te[te.row_type.isin(v)]) for k, v in PAIRS.items()}
    en = lambda d: d[d.source == "enron"]  # noqa: E731
    out["source_x_inserted_enron_only"] = probe(en(tr), en(va), "source_x_inserted", en(te))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(tr.text)
    lr = LogisticRegression(max_iter=1000).fit(Xtr, tr.label.to_numpy(int))
    out["content_ceiling"] = {s: auroc(d.label.to_numpy(int), lr.predict_proba(vec.transform(d.text))[:, 1])
                              for s, d in (("val", va), ("test", te))}
    fails = [n for n in GATED if not LO <= out[n]["val_auroc"] <= HI]
    fails += [f"length_{k}" for k in PAIRS if not LO <= out["length_by_pair"][k]["val_auroc"] <= HI]
    out["gate"] = {"range": [LO, HI], "gated": [*GATED, *(f"length_{k}" for k in PAIRS)], "failed": fails}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "probes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    if fails:
        print(f"STOP: probes outside [{LO}, {HI}]: {fails}")
        sys.exit(5)


if __name__ == "__main__":
    main()
