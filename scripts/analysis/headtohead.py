"""
headtohead.py
=============
Paired cluster bootstrap between models (added after plan v2, not in the registered plan).

Differences M3-M0, M3-M1, M3-M2, M2-M1, M1-M0 in AUROC and oracle TPR at 1% and 5% FPR, on v4 test, the BIPIA rows
of v4 test, AD-Matched, AD-Shift and TB-Matched. raipi.metrics.paired_cluster_bootstrap, 1,000 resamples, seed 0,
clusters = the cluster column of the score files (as in the course test). The statistic of a model on one resample
is the mean over its runs (M1-M3: seeds 0-4; M0: one run). An oracle TPR is "n/a (n_clean = N)" where the clean-row
gate of raipi.metrics applies to the evaluated set (1%: fewer than 500 clean rows; 5%: fewer than 100).

    .venv/bin/python scripts/analysis/headtohead.py
Writes results/analysis/headtohead.json and headtohead.csv.
"""

import hashlib
import multiprocessing as mp

import numpy as np
import pandas as pd

import common as C
from raipi.metrics import auroc, oracle_tpr_at_fpr, paired_cluster_bootstrap

PAIRS = (("M3", "M0"), ("M3", "M1"), ("M3", "M2"), ("M2", "M1"), ("M1", "M0"))
SETS = ("v4 test", "v4 test / bipia", "AD-Matched", "AD-Shift", "TB-Matched")
METRICS = {"auroc": None, "oracle_tpr_at_1pct_fpr": 0.01, "oracle_tpr_at_5pct_fpr": 0.05}
STACKS = {}


def run_metric(y, s, target):
    if target is None:
        return auroc(y, s)
    r = oracle_tpr_at_fpr(y, s, target)
    if r["status"] != "ok":
        raise ValueError(r["status"])
    return r["tpr"]


def memoised(fn):
    """Resamples are identical for every pair (same clusters, seed), so a model's statistic is computed once."""
    cache = {}

    def g(idx):
        k = hashlib.blake2b(np.ascontiguousarray(idx).tobytes(), digest_size=16).digest()
        if k not in cache:
            try:
                cache[k] = fn(idx)
            except ValueError as e:
                cache[k] = e
        if isinstance(cache[k], Exception):
            raise cache[k]
        return cache[k]
    return g


def one_set(name):
    st = STACKS[name]
    out = {"n_injected": int(st.y.sum()), "n_clean": int((st.y == 0).sum()), "n_clusters":
           int(st.meta.cluster.nunique()), "metrics": {}}
    clusters = st.meta.cluster.to_numpy()
    for mname, target in METRICS.items():
        gate = None if target is None else oracle_tpr_at_fpr(st.y, st.S["M0"][0], target)["status"]
        if gate not in (None, "ok"):
            out["metrics"][mname] = {"status": gate}
            continue
        stats = {m: memoised(lambda i, S=st.S[m]: float(np.mean([run_metric(st.y[i], s[i], target) for s in S])))
                 for m in C.MODELS}
        res = {}
        for a, b in PAIRS:
            r = paired_cluster_bootstrap(stats[a], stats[b], clusters, 1000, 0)
            res[f"{a}-{b}"] = {"status": "ok", **r, "ci_excludes_zero": bool(r["ci"][0] > 0 or r["ci"][1] < 0)}
        out["metrics"][mname] = res
    return name, out


def main():
    runs = C.load_runs()
    STACKS.update(C.build_stacks(runs, SETS, v3=False))
    with mp.get_context("fork").Pool(len(SETS)) as p:
        results = dict(p.map(one_set, SETS))
    C.write_json(C.clean({"resamples": 1000, "seed": 0, "pairs": [f"{a}-{b}" for a, b in PAIRS],
                          "statistic": "mean over runs of the metric on each resample", "sets": results}),
                 C.OUT / "headtohead.json")
    flat = []
    for s, o in results.items():
        for m, per in o["metrics"].items():
            for pair in (f"{a}-{b}" for a, b in PAIRS):
                r = per.get(pair, per)
                ok = r.get("status") == "ok"
                flat.append({"set": s, "metric": m, "pair": pair, "n_injected": o["n_injected"],
                             "n_clean": o["n_clean"], "status": r.get("status"),
                             "diff": r["point"] if ok else None, "ci_low": r["ci"][0] if ok else None,
                             "ci_high": r["ci"][1] if ok else None, "n_invalid": r["n_invalid"] if ok else None,
                             "model_a": r["point_a"] if ok else None, "model_b": r["point_b"] if ok else None,
                             "ci_excludes_zero": r["ci_excludes_zero"] if ok else None})
    C.write_csv(pd.DataFrame(flat), C.OUT / "headtohead.csv")
    print(pd.DataFrame(flat).drop(columns=["n_injected", "n_clean"]).to_string())


if __name__ == "__main__":
    main()
