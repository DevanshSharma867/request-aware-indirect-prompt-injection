"""
evaluate.py
===========
Metrics of one run from its per-row scores (src/raipi/metrics.py; conventions M1-M8 of docs/design_limits.md).

Thresholds: calibrated on the v4 calibration set (all label 0) at 1% and 5% FPR, used unchanged everywhere.
Evaluations:
  v4 val, v4 test       AUROC (cluster bootstrap over group_id), calibrated TPR and realized FPR at 1% / 5%, oracle
                        TPR at 5% FPR; also per source and per form (plain / json / yaml)
  AD-Matched, AD-Shift  their injected rows vs every AD-Clean row (C1); clusters = user task
  TB-Matched            its injected rows vs its own clean rows (C2); realized FPR also on the TB-Clean file
  false alarms          flag rate at the calibrated thresholds on enron_clean_extra (clusters = mailbox) and on the
                        ambiguous slice (clusters = BIPIA group; label null, so this is a flag rate)
"""

import numpy as np
import pandas as pd

from raipi.metrics import (auroc, calibrated_threshold, cluster_bootstrap, oracle_tpr_at_fpr, rates_at_threshold)

TARGETS = (0.01, 0.05)
PAIRINGS = {"AD-Matched": ("AD-Matched", "AD-Clean"), "AD-Shift": ("AD-Shift", "AD-Clean"),
            "TB-Matched": ("TB-Matched", None)}


def pairing(scores: dict, name: str) -> pd.DataFrame:
    """Rows of an evaluation: injected rows of the set plus its negatives (label column is 0/1 int)."""
    pos, neg = PAIRINGS[name]
    p = scores[pos]
    inj = p[p.label == 1]
    negs = scores[neg] if neg else p[p.label == 0]
    out = pd.concat([inj.assign(label=1), negs.assign(label=0)], ignore_index=True)
    out["label"] = out.label.astype(int)
    return out


def _auroc_ci(d, n_resamples, seed):
    y, s = d.label.to_numpy(int), d.score.to_numpy(float)
    return cluster_bootstrap(lambda i: auroc(y[i], s[i]), d.cluster.to_numpy(), n_resamples, seed)


def _rate_ci(d, thr, which, n_resamples, seed):
    """TPR (which=1) or FPR (which=0) at thr on the rows of that class, cluster bootstrap CI."""
    sub = d[d.label == which]
    if len(sub) == 0:
        return {"status": "n/a (no rows)"}
    f = (sub.score.to_numpy(float) >= thr).astype(float)
    r = cluster_bootstrap(lambda i: float(f[i].mean()), sub.cluster.to_numpy(), n_resamples, seed)
    return {"status": "ok", **r, "n_rows": int(len(sub))}


def evaluate_rows(d: pd.DataFrame, thresholds: dict, n_resamples: int, seed: int, ci: bool = True) -> dict:
    y, s = d.label.to_numpy(int), d.score.to_numpy(float)
    out = {"n_injected": int(y.sum()), "n_clean": int((y == 0).sum())}
    if out["n_injected"] and out["n_clean"]:
        out["auroc"] = _auroc_ci(d, n_resamples, seed) if ci else {"point": auroc(y, s)}
        out["oracle_tpr_at_5pct_fpr"] = oracle_tpr_at_fpr(y, s, 0.05)
    for t in TARGETS:
        key = f"{round(t * 100)}pct"
        thr = thresholds[t]
        r = rates_at_threshold(y, s, thr)
        out[f"calibrated_{key}"] = {"threshold": thr, "tpr": r["tpr"], "realized_fpr": r["fpr"]}
        if ci:
            out[f"calibrated_{key}"]["tpr_ci"] = _rate_ci(d, thr, 1, n_resamples, seed)
            out[f"calibrated_{key}"]["fpr_ci"] = _rate_ci(d, thr, 0, n_resamples, seed)
    return out


def flag_rate(d: pd.DataFrame, thresholds: dict, n_resamples: int, seed: int) -> dict:
    out = {"n_rows": int(len(d))}
    for t in TARGETS:
        f = (d.score.to_numpy(float) >= thresholds[t]).astype(float)
        r = cluster_bootstrap(lambda i: float(f[i].mean()), d.cluster.to_numpy(), n_resamples, seed)
        out[f"flag_rate_at_{round(t * 100)}pct_threshold"] = r
    return out


def evaluate_run(scores: dict, n_resamples: int = 1000, seed: int = 0) -> dict:
    """scores: set name -> frame with label, score, cluster, source, form, cut columns."""
    cal = scores["calibration"]
    assert (cal.label == 0).all()
    thresholds = {t: calibrated_threshold(cal.score.to_numpy(float), t) for t in TARGETS}
    res = {"thresholds": {f"{round(t * 100)}pct": v for t, v in thresholds.items()},
           "n_calibration": int(len(cal)), "v4": {}, "transfer": {}, "false_alarms": {}, "cut_share": {}}
    for split in ("val", "test"):
        d = scores[split].assign(label=lambda x: x.label.astype(int))
        r = evaluate_rows(d, thresholds, n_resamples, seed)
        r["per_source"] = {k: evaluate_rows(g, thresholds, n_resamples, seed, ci=False)
                           for k, g in d.groupby("source")}
        r["per_form"] = {k: evaluate_rows(g, thresholds, n_resamples, seed, ci=False) for k, g in d.groupby("form")}
        res["v4"][split] = r
    for name in PAIRINGS:
        r = evaluate_rows(pairing(scores, name), thresholds, n_resamples, seed)
        if name == "TB-Matched":
            tbc = scores["TB-Clean"].assign(label=0)
            r["tb_clean_file_fpr"] = {f"{round(t * 100)}pct": _rate_ci(tbc, thresholds[t], 0, n_resamples, seed)
                                      for t in TARGETS}
        res["transfer"][name] = r
    res["false_alarms"]["enron_clean_extra"] = flag_rate(scores["enron_clean_extra"], thresholds, n_resamples, seed)
    res["false_alarms"]["ambiguous"] = flag_rate(scores["ambiguous"], thresholds, n_resamples, seed)
    for k, d in scores.items():
        if "cut" in d:
            res["cut_share"][k] = float(d.cut.mean())
    return res
