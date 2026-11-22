"""
common.py
=========
Shared loaders for the analysis scripts in scripts/analysis/ (added after plan v2, not in the registered plan).
Read-only on data/ and results/stage1/; writes only to results/analysis/.

Runs come from docs/canonical_runs.json through scripts/stage1_results_table.py:load_canonical (same refusals as the
course results table). Evaluation sets follow raipi.stage1.evaluate.pairing (AD-Matched and AD-Shift injected rows
against every AD-Clean row; TB-Matched against its own clean rows); v4 test is the course test split. Rows are
aligned across runs by row_key.

Run the scripts from the repository root with the project venv:
    .venv/bin/python scripts/analysis/<script>.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage1_results_table as T  # noqa: E402
from raipi.stage1 import data as D  # noqa: E402
from raipi.metrics import calibrated_threshold  # noqa: E402
from raipi.stage1.evaluate import PAIRINGS, pairing  # noqa: E402

LABEL = "added after plan v2, not in the registered plan"
OUT = ROOT / "results" / "analysis"
MODELS = ("M0", "M1", "M2", "M3")
V3 = "V3-DeBERTa"
SET_NAMES = ("v4 test", "v4 test / llmail", "v4 test / enron", "v4 test / bipia", "AD-Matched", "AD-Shift",
             "TB-Matched")
THRESHOLDS = ("0.5", "cal1", "cal5")
THRESHOLD_TEXT = {"0.5": "0.5 on probability", "cal1": "calibrated 1% FPR", "cal5": "calibrated 5% FPR"}
V3_PREFIX = {"AD-Clean": "adclean", "AD-Matched": "admatched", "AD-Shift": "adshift", "TB-Matched": "tbeval"}


def write_csv(df: pd.DataFrame, path: Path):
    with open(path, "w") as f:
        f.write(f"# {LABEL}\n")
        df.to_csv(f, index=False)


def write_json(obj, path: Path):
    path.write_text(json.dumps({"label": LABEL, **obj}, indent=1, allow_nan=False) + "\n")


def clean(o):
    """NaN / inf -> None, numpy scalars -> Python, so the result is strict JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def load_runs() -> dict:
    """model -> list of {seed, path, scores: {set: frame}, thresholds: {"cal1","cal5"}, metrics}, canonical runs only."""
    out = {}
    for r in T.load_canonical(T.CANONICAL):
        m = json.loads((r["path"] / "metrics.json").read_text())
        out.setdefault(r["model"], []).append({
            "seed": r["seed"], "path": r["path"], "scores": T.run_scores(r["path"]), "metrics": m,
            "thresholds": {"0.5": 0.5, "cal1": m["thresholds"]["1pct"], "cal5": m["thresholds"]["5pct"]}})
    for v in out.values():
        v.sort(key=lambda r: r["seed"])
    assert set(out) == set(MODELS), set(out)
    return out


def _rows(name: str, scores: dict) -> pd.DataFrame:
    if name.startswith("v4 test"):
        d = scores["test"]
        if "/" in name:
            d = d[d.source == name.split("/")[1].strip()]
        d = d.assign(label=d.label.astype(int))
    else:
        d = pairing(scores, name)
    return d[["row_key", "label", "cluster", "source", "form", "row_type", "score"]].reset_index(drop=True)


_EXTRA = {}


def _extras() -> dict:
    """row_key -> columns not in the score files: insertion position, BIPIA attack category (v4 test); attack
    style, suite, tool function (transfer sets)."""
    if not _EXTRA:
        t = pd.read_parquet(D.V4_DIR / "test.parquet", columns=["row_id", "insertion_position", "attack_category"])
        _EXTRA["v4"] = t.rename(columns={"row_id": "row_key"}).set_index("row_key")
        rows = []
        for s, (fname, prefix) in D.TRANSFER.items():
            j = pd.read_json(D.TRANSFER_DIR / fname, lines=True)
            if "attack" not in j:
                j["attack"] = "none"
            rows.append(pd.DataFrame({"row_key": [f"{prefix}_{i:05d}" for i in range(len(j))],
                                      "attack": j.attack.values, "suite": j.suite.values,
                                      "function": j["function"].values}))
        _EXTRA["transfer"] = pd.concat(rows).set_index("row_key")
    return _EXTRA


class Stack:
    """One evaluation set: `meta` (row_key, label, cluster, source, row_type, + extras) and `S[model]` = array
    (runs x rows) of scores, rows aligned by row_key across all runs."""

    def __init__(self, name, runs):
        self.name = name
        ref = _rows(name, runs["M0"][0]["scores"])
        self.meta = ref.drop(columns="score")
        ex = _extras()
        if name.startswith("v4 test"):
            e = ex["v4"].reindex(self.meta.row_key)
            self.meta["insertion_position"] = e.insertion_position.fillna("(none)").to_numpy()
            self.meta["attack_category"] = e.attack_category.fillna("(none)").to_numpy()
        else:
            e = ex["transfer"].reindex(self.meta.row_key)
            for c in ("attack", "suite", "function"):
                self.meta[c] = e[c].to_numpy()
        self.y = self.meta.label.to_numpy(int)
        self.S = {}
        for m, rs in runs.items():
            arr = []
            for r in rs:
                d = _rows(name, r["scores"])
                assert (d.row_key.values == ref.row_key.values).all() and (d.label.values == ref.label.values).all()
                arr.append(d.score.to_numpy(float))
            self.S[m] = np.stack(arr)

    def add_v3(self):
        """Old V3 DeBERTa (5 imported runs): transfer sets only."""
        if self.name not in PAIRINGS:
            return
        arr = []
        for run in sorted(T.OLD.iterdir(), key=lambda p: int(p.name.rsplit("_seed", 1)[1])):
            d = pd.read_csv(run / "predictions_agent.csv").set_index("id")
            s = d.prob.reindex(self.meta.row_key)
            assert s.notna().all() and (d.label.reindex(self.meta.row_key).to_numpy() == self.y).all(), run
            arr.append(s.to_numpy(float))
        self.S[V3] = np.stack(arr)


def build_stacks(runs, names=SET_NAMES, v3=True) -> dict:
    out = {n: Stack(n, runs) for n in names}
    if v3:
        for s in out.values():
            s.add_v3()
    return out


def confusion(y, s, thr) -> dict:
    flag = np.asarray(s) >= thr
    y = np.asarray(y)
    return {"TP": int((flag & (y == 1)).sum()), "FP": int((flag & (y == 0)).sum()),
            "TN": int((~flag & (y == 0)).sum()), "FN": int((~flag & (y == 1)).sum())}


def derived(c: dict) -> dict:
    """Metrics from a confusion matrix. Precision is 0 with no flagged rows (design_limits M8); recall, F1 and
    balanced accuracy are NaN where the needed class is absent."""
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    n = tp + fp + tn + fn
    pos, neg = tp + fn, tn + fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    f1 = (2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0) if pos else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / n,
            "balanced_accuracy": (rec + spec) / 2 if pos and neg else float("nan")}


def seed_mean_threshold(runs, model, target=0.01):
    """Calibrated threshold of the seed-mean score: the run rule (calibrated_threshold) applied to the mean over
    runs of the calibration scores. Returns (threshold, mean of stored per-run thresholds, stored thresholds)."""
    rs = runs[model]
    cal = np.stack([r["scores"]["calibration"].sort_values("row_key").score.to_numpy() for r in rs]).mean(axis=0)
    thr = calibrated_threshold(cal, target)
    stored = [r["thresholds"]["cal1" if target == 0.01 else "cal5"] for r in rs]
    if len(rs) == 1:
        assert abs(thr - stored[0]) < 1e-12, (thr, stored)
    return thr, float(np.mean(stored)), stored
