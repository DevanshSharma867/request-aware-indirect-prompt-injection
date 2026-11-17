"""
metrics.py
==========
Evaluation metrics for injection detectors. Label 1 = injected, 0 = clean; a higher score means "more likely
injected"; a row is flagged when its score is >= the threshold. Conventions and their effect on results are listed
in docs/design_limits.md (M1-M8).

Point metrics
  auroc                         Mann-Whitney AUROC, ties count 1/2
  clean_gate                    "n/a (n_clean = N)" below the minimum clean rows for a FPR target (MIN_CLEAN)
  oracle_tpr_at_fpr             threshold chosen on the evaluated rows: TPR, threshold, realized FPR
  calibrated_threshold          threshold from a separate clean set
  rates_at_threshold            TPR and FPR at a given threshold
  calibrated_tpr_at_fpr         threshold from a separate clean set, TPR and realized FPR on the evaluated rows
  classification_at_threshold   precision, recall, per-class F1 and macro-F1
  pair_accuracy                 share of pairs ranked correctly (tie = 0.5)
  task_macro                    unweighted mean of a statistic over tasks

Uncertainty
  cluster_bootstrap             percentile CI, whole clusters resampled with replacement, optional strata
  paired_cluster_bootstrap      CI of the difference of two statistics on the same rows and resamples

Statistics passed to task_macro and the bootstraps are functions of a row-index array (into the caller's data),
for example `lambda idx: auroc(y[idx], s[idx])`. They raise ValueError when undefined on a sample.
"""

from math import floor

import numpy as np
from scipy.stats import rankdata

MIN_CLEAN = {0.01: 500, 0.05: 100}  # minimum clean rows behind a TPR at this FPR target (design_limits M4)
EPS = 1e-9  # absorbs floating-point error in target_fpr * n (design_limits M2, M3)
DEFAULT_RESAMPLES, DEFAULT_SEED = 1000, 0


def _labels_scores(labels, scores):
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape:
        raise ValueError(f"labels {y.shape} and scores {s.shape} must be 1-D of equal length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 (clean) or 1 (injected)")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return y.astype(int), s


def auroc(labels, scores) -> float:
    """P(score of an injected row > score of a clean row) + 0.5 * P(equal). Raises ValueError without both classes."""
    y, s = _labels_scores(labels, scores)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError(f"AUROC needs both classes (injected {n1}, clean {n0})")
    ranks = rankdata(s)  # average ranks: a tie contributes 1/2
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _allowed_flags(target_fpr: float, n_clean: int) -> int:
    return floor(target_fpr * n_clean + EPS)


def clean_gate(n_clean: int, target_fpr: float):
    """None if a TPR at `target_fpr` may be reported with `n_clean` clean rows, else "n/a (n_clean = N)"."""
    if target_fpr not in MIN_CLEAN:
        raise ValueError(f"no clean-row gate defined for target FPR {target_fpr} (defined: {sorted(MIN_CLEAN)})")
    return None if n_clean >= MIN_CLEAN[target_fpr] else f"n/a (n_clean = {n_clean})"


def oracle_tpr_at_fpr(labels, scores, target_fpr: float) -> dict:
    """
    Threshold chosen on the evaluated rows: among thresholds (observed scores and +inf) whose FPR is <= target, the
    highest TPR, and the smallest threshold reaching it. Returns status, tpr, threshold, realized_fpr, n_injected,
    n_clean; status is "n/a (n_clean = N)" below the clean-row gate (then no tpr).
    """
    y, s = _labels_scores(labels, scores)
    inj, cln = np.sort(s[y == 1]), np.sort(s[y == 0])
    out = {"n_injected": len(inj), "n_clean": len(cln)}
    gate = clean_gate(len(cln), target_fpr)
    if gate or len(inj) == 0:
        return {"status": gate or "n/a (no injected rows)", **out}
    cand = np.append(np.unique(s), np.inf)
    n_inj_flag = len(inj) - np.searchsorted(inj, cand, side="left")  # rows with score >= threshold
    n_cln_flag = len(cln) - np.searchsorted(cln, cand, side="left")
    ok = n_cln_flag <= _allowed_flags(target_fpr, len(cln))
    best = n_inj_flag[ok].max()
    i = np.flatnonzero(ok & (n_inj_flag == best))[0]  # cand is ascending: first = smallest threshold
    return {"status": "ok", "tpr": float(best / len(inj)), "threshold": float(cand[i]),
            "realized_fpr": float(n_cln_flag[i] / len(cln)), **out}


def calibrated_threshold(clean_scores, target_fpr: float) -> float:
    """Just above the (k+1)-th largest clean score, k = floor(target_fpr * n): at most k clean rows score >= it,
    ties included. -inf if k >= n."""
    s = np.sort(np.asarray(clean_scores, dtype=float))[::-1]
    if len(s) == 0:
        raise ValueError("no clean scores")
    k = _allowed_flags(target_fpr, len(s))
    return float("-inf") if k >= len(s) else float(np.nextafter(s[k], np.inf))


def rates_at_threshold(labels, scores, threshold: float) -> dict:
    """TPR on injected rows and FPR on clean rows when flagging score >= threshold (NaN for an absent class)."""
    y, s = _labels_scores(labels, scores)
    flag = s >= threshold
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return {"tpr": float(flag[y == 1].mean()) if n1 else float("nan"),
            "fpr": float(flag[y == 0].mean()) if n0 else float("nan"),
            "threshold": float(threshold), "n_injected": n1, "n_clean": n0}


def calibrated_tpr_at_fpr(labels, scores, calib_clean_scores, target_fpr: float) -> dict:
    """Threshold from a separate clean set (gated on its size), then TPR and realized FPR on the evaluated rows."""
    n_cal = len(np.asarray(calib_clean_scores))
    gate = clean_gate(n_cal, target_fpr)
    if gate:
        return {"status": gate, "n_clean_calibration": n_cal}
    r = rates_at_threshold(labels, scores, calibrated_threshold(calib_clean_scores, target_fpr))
    return {"status": "ok", "tpr": r["tpr"], "realized_fpr": r["fpr"], "threshold": r["threshold"],
            "n_clean_calibration": n_cal, "n_injected": r["n_injected"], "n_clean": r["n_clean"]}


def classification_at_threshold(labels, scores, threshold: float) -> dict:
    """Precision, recall and F1 of the injected class, F1 of the clean class, and their mean (macro-F1).
    Precision is 0 with no predicted positives; F1 is 0 when precision + recall = 0 (design_limits M8)."""
    y, s = _labels_scores(labels, scores)
    pred = (s >= threshold).astype(int)

    def prf(pos):
        tp = int(((pred == pos) & (y == pos)).sum())
        p = tp / int((pred == pos).sum()) if (pred == pos).any() else 0.0
        r = tp / int((y == pos).sum()) if (y == pos).any() else 0.0
        return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)

    p1, r1, f1 = prf(1)
    _, _, f0 = prf(0)
    return {"precision": p1, "recall": r1, "f1_injected": f1, "f1_clean": f0, "macro_f1": (f1 + f0) / 2,
            "threshold": float(threshold)}


def pair_accuracy(higher, lower) -> float:
    """Mean over pairs of 1 if higher[i] > lower[i], 0.5 if equal, 0 otherwise. `higher` holds the scores that
    should be higher (e.g. the injected member of each pair)."""
    h, lo = np.asarray(higher, dtype=float), np.asarray(lower, dtype=float)
    if h.shape != lo.shape or h.ndim != 1 or len(h) == 0:
        raise ValueError("pair_accuracy needs two non-empty 1-D arrays of equal length")
    return float(np.mean((h > lo) + 0.5 * (h == lo)))


def task_macro(statistic, tasks, idx=None) -> dict:
    """Unweighted mean over tasks of statistic(row indices of the task). Tasks where the statistic raises
    ValueError are left out and listed in `excluded` (design_limits M6); ValueError if every task is."""
    tasks = np.asarray(tasks)
    idx = np.arange(len(tasks)) if idx is None else np.asarray(idx)
    per_task, excluded = {}, []
    for t in np.unique(tasks[idx]):
        try:
            per_task[t.item() if hasattr(t, "item") else t] = float(statistic(idx[tasks[idx] == t]))
        except ValueError:
            excluded.append(t.item() if hasattr(t, "item") else t)
    if not per_task:
        raise ValueError("statistic undefined on every task")
    return {"value": float(np.mean(list(per_task.values()))), "per_task": per_task, "excluded": excluded}


def _cluster_resamples(clusters, n_resamples, seed, strata):
    """Yields row-index arrays, each the rows of clusters drawn with replacement (per stratum if given)."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(inv, minlength=len(uniq)))[:-1])  # rows of each cluster
    if strata is None:
        groups = [np.arange(len(uniq))]
    else:
        strata = np.asarray(strata)
        if strata.shape != clusters.shape:
            raise ValueError("strata must have one value per row")
        cs = [np.unique(strata[r]) for r in rows]
        if any(len(c) != 1 for c in cs):
            raise ValueError("every cluster must lie in exactly one stratum")
        cs = np.array([c[0] for c in cs])
        groups = [np.flatnonzero(cs == v) for v in np.unique(cs)]
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        pick = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        yield np.concatenate([rows[c] for c in pick])


def _value(statistic, idx):
    try:
        v = float(statistic(idx))
    except ValueError:
        return float("nan")
    return v


def _ci(vals, alpha):
    vals = np.asarray(vals, dtype=float)
    ok = vals[np.isfinite(vals)]
    if len(ok) == 0:
        return [float("nan"), float("nan")], len(vals)
    lo, hi = np.percentile(ok, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)], int(len(vals) - len(ok))


def cluster_bootstrap(statistic, clusters, n_resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
                      strata=None, alpha: float = 0.05) -> dict:
    """
    Percentile CI of statistic(row indices). Each resample draws whole clusters with replacement (as many as
    observed; per stratum when `strata` is given, one value per row, constant within a cluster). Resamples where
    the statistic raises ValueError are dropped and counted in n_invalid. Deterministic for a fixed seed.
    """
    n = len(np.asarray(clusters))
    vals = [_value(statistic, idx) for idx in _cluster_resamples(clusters, n_resamples, seed, strata)]
    ci, n_invalid = _ci(vals, alpha)
    return {"point": float(statistic(np.arange(n))), "ci": ci, "n_resamples": n_resamples, "n_invalid": n_invalid,
            "seed": seed, "n_clusters": int(len(np.unique(np.asarray(clusters))))}


def paired_cluster_bootstrap(statistic_a, statistic_b, clusters, n_resamples: int = DEFAULT_RESAMPLES,
                             seed: int = DEFAULT_SEED, strata=None, alpha: float = 0.05) -> dict:
    """CI of statistic_a - statistic_b, both evaluated on the same cluster resamples of the same rows (two models
    scored on identical rows). A resample where either statistic is undefined is dropped and counted."""
    n = len(np.asarray(clusters))
    diffs = []
    for idx in _cluster_resamples(clusters, n_resamples, seed, strata):
        a, b = _value(statistic_a, idx), _value(statistic_b, idx)
        diffs.append(a - b)
    ci, n_invalid = _ci(diffs, alpha)
    pa, pb = float(statistic_a(np.arange(n))), float(statistic_b(np.arange(n)))
    return {"point": pa - pb, "point_a": pa, "point_b": pb, "ci": ci, "n_resamples": n_resamples,
            "n_invalid": n_invalid, "seed": seed, "n_clusters": int(len(np.unique(np.asarray(clusters))))}
