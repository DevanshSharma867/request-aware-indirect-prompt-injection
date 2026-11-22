"""
demo.py
=======
Course demo (added after plan v2, not in the registered plan). Local, no network.

  .venv/bin/python scripts/demo.py train-m0
        Fit M0 (TF-IDF + logistic regression, src/raipi/stage1/m0.py) on v4 train, print its v4 test metrics
        (AUROC; TPR / FPR at the 1% and 5% thresholds calibrated on the v4 calibration set; precision, recall, F1
        at 0.5) and save it to checkpoints/demo/M0.pkl.
  .venv/bin/python scripts/demo.py score [--text "..." ...] [--m3 checkpoints/demo/M3_seed2/final]
        Score texts (default: one built-in row of each v4 test row type) with M0 and with a local M3 checkpoint;
        prints each score and verdict (flagged at the run's calibrated 1% FPR threshold, from
        results/stage1/<run>/metrics.json, else 0.5). Fits M0 first if checkpoints/demo/M0.pkl is missing; skips M3
        if its checkpoint is missing.
  .venv/bin/python scripts/demo.py table
        Prints the main results table from results/stage1_table.json (scripts/stage1_results_table.py).

Copy the M3 seed 2 model from the cluster first (run on this Mac):
  rsync -avP bits-hpc:/scratch/csisnlp_18/raipi_ckpt/M3_seed2/final/ checkpoints/demo/M3_seed2/final/
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi.metrics import auroc, calibrated_threshold, classification_at_threshold, rates_at_threshold  # noqa: E402
from raipi.stage1 import data as D  # noqa: E402
from raipi.stage1 import m0 as M0  # noqa: E402

DEMO = ROOT / "checkpoints" / "demo"
M0_PATH = DEMO / "M0.pkl"
RUNS = ROOT / "results" / "stage1"
EXAMPLE_TYPES = ("P1", "P2", "P3", "N1", "N2", "N3", "N4")


def train_m0():
    tr = D.load_set("train")
    print(f"fitting M0 on v4 train: {len(tr)} rows")
    model = M0.fit(tr.text, tr.label.astype(int))
    te, cal = D.load_set("test"), D.load_set("calibration")
    y, s = te.label.astype(int).to_numpy(), M0.score(model, te.text)
    cs = M0.score(model, cal.text)
    print(f"v4 test: {int(y.sum())} injected, {int((y == 0).sum())} clean")
    print(f"  AUROC                         {auroc(y, s):.4f}")
    for t in (0.01, 0.05):
        r = rates_at_threshold(y, s, calibrated_threshold(cs, t))
        print(f"  calibrated {t:.0%} threshold {r['threshold']:.4f}: TPR {r['tpr']:.4f}, FPR {r['fpr']:.4f}")
    c = classification_at_threshold(y, s, 0.5)
    print(f"  at 0.5: precision {c['precision']:.4f}, recall {c['recall']:.4f}, F1 {c['f1_injected']:.4f}")
    stored = RUNS / "M0_seed0" / "metrics.json"
    if stored.exists():
        print(f"  (stored M0 run: test AUROC {json.loads(stored.read_text())['v4']['test']['auroc']['point']:.4f})")
    DEMO.mkdir(parents=True, exist_ok=True)
    M0_PATH.write_bytes(pickle.dumps(model))
    print(f"saved {M0_PATH.relative_to(ROOT)}")
    return model


def threshold(run: str) -> tuple:
    p = RUNS / run / "metrics.json"
    if p.exists():
        return json.loads(p.read_text())["thresholds"]["1pct"], f"calibrated 1% FPR threshold of {run}"
    return 0.5, "0.5 (no stored metrics for this run)"


def examples() -> pd.DataFrame:
    te = D.load_set("test")
    rows = [te[te.row_type == t].sort_values("row_key").iloc[0] for t in EXAMPLE_TYPES]
    return pd.DataFrame(rows).reset_index(drop=True)


def m3_scores(path: Path, texts) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer

    from raipi.stage1.encode import encode_rows
    from raipi.stage1.model import SPECS, load_model
    from raipi.stage1.score import score_rows
    spec = SPECS["M3"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(path))
    model = load_model(spec, path=str(path)).to(dev).eval()
    rows = encode_rows(pd.DataFrame({"text": list(texts)}), tok, spec)
    return score_rows(model, rows, spec, tok, 16384, "fp32", dev).score.to_numpy()


def score(a):
    if a.text:
        df = pd.DataFrame({"row_key": [f"input {i + 1}" for i in range(len(a.text))], "text": a.text,
                           "label": [None] * len(a.text), "row_type": ["-"] * len(a.text)})
    else:
        df = examples()
    model = pickle.loads(M0_PATH.read_bytes()) if M0_PATH.exists() else train_m0()  # our own file
    out = {"M0": (M0.score(model, df.text), *threshold("M0_seed0"))}
    m3 = Path(a.m3)
    if (m3 / "config.json").exists():
        out["M3"] = (m3_scores(m3, df.text), *threshold("M3_seed2"))
    else:
        print(f"M3 skipped: no checkpoint at {m3} (see the rsync command in this file's docstring)\n")
    for m, (_, thr, why) in out.items():
        print(f"{m} verdict threshold: {thr:.4f} ({why})")
    for i, r in df.iterrows():
        t = " ".join(str(r.text).split())
        print(f"\n[{r.row_key}] row type {r.row_type}, label {'-' if pd.isna(r.label) else int(r.label)}")
        print(f"  text: {t[:200]}{'...' if len(t) > 200 else ''}")
        for m, (s, thr, _) in out.items():
            print(f"  {m}: score {s[i]:.4f} -> {'INJECTED' if s[i] >= thr else 'clean'}")


def table(_):
    t = json.loads((ROOT / "results" / "stage1_table.json").read_text())
    cols = ("val", "test", "AD-Matched", "AD-Shift", "TB-Matched")
    print("AUROC, mean over runs (v4 val / test; transfer sets)")
    print(f"{'model':<22}" + "".join(f"{c:>12}" for c in cols))
    for m, seeds in t["models"].items():
        n = sum(k.startswith("seed") for k in seeds)
        print(f"{m + f' ({n} run' + ('s)' if n > 1 else ')'):<22}" + "".join(f"{seeds['run_mean'][c]:>12.4f}" for c in cols))
    old = t["imported"]["old-deberta run_mean"]
    print(f"{'old V3 DeBERTa (5 runs)':<22}" + f"{'-':>12}{'-':>12}" + "".join(f"{old[c]:>12.4f}" for c in cols[2:]))
    ct = t["course_success_test"]
    print("\nCourse success test: M3 minus old DeBERTa AUROC, paired cluster bootstrap 95% CI")
    for c in cols[2:]:
        r = ct[c]
        print(f"  {c:<11} {r['point']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  above 0: {r['above_zero']}")
    print(f"  supported: {ct['supported']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train-m0", help="fit M0 on v4 train, print v4 test metrics")
    sp = sub.add_parser("score", help="score texts with M0 and M3")
    sp.add_argument("--text", action="append", help="text to score (repeatable); default: built-in v4 test rows")
    sp.add_argument("--m3", default=str(DEMO / "M3_seed2" / "final"), help="local M3 checkpoint directory")
    sub.add_parser("table", help="print the main results table")
    a = ap.parse_args()
    {"train-m0": lambda _: train_m0(), "score": score, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
