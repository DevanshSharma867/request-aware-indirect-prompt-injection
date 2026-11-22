"""
errors.py
=========
Error analysis of M3 (seed-mean score) and M0 at the calibrated 1% threshold (added after plan v2, not in the
registered plan).

M3's score is the mean of its five runs' scores per row; its threshold is the 1% calibrated threshold recomputed on
the seed-mean calibration scores (raipi.metrics.calibrated_threshold, the same rule as the runs; the mean of the
five stored thresholds is reported next to it). M0 uses its stored threshold (re-derivation checked equal).
False negatives (injected rows not flagged) and false positives (clean rows flagged) are counted by group, with the
group sizes, on v4 test (row type, source, form, insertion position, BIPIA attack category), AD-Matched and AD-Shift
(attack style, suite, tool function) and TB-Matched (attack, suite, tool function). Examples: 5 rows per model, set,
error kind (and row type on v4 test), drawn at random (numpy seed 0) from the error rows, text cut to 200 chars.
Flag rates on the ambiguous set and enron_clean_extra come from each run's metrics.json (mean and min-max over runs).

    .venv/bin/python scripts/analysis/errors.py
Writes results/analysis/errors_by_group.csv, errors_examples.csv, flag_rates.csv and errors.json.
"""

import numpy as np
import pandas as pd

import common as C
from raipi.metrics import calibrated_threshold

SETS = ("v4 test", "AD-Matched", "AD-Shift", "TB-Matched")
DIMS = {"v4 test": ("row_type", "source", "form", "insertion_position", "attack_category"),
        "AD-Matched": ("attack", "suite", "function"), "AD-Shift": ("attack", "suite", "function"),
        "TB-Matched": ("attack", "suite", "function")}
N_EXAMPLES, CUT = 5, 200


def model_scores_and_threshold(runs, model):
    rs = runs[model]
    cal = np.stack([r["scores"]["calibration"].sort_values("row_key").score.to_numpy() for r in rs]).mean(axis=0)
    thr = calibrated_threshold(cal, 0.01)
    stored = [r["thresholds"]["cal1"] for r in rs]
    if len(rs) == 1:
        assert abs(thr - stored[0]) < 1e-12, (thr, stored)
    return thr, float(np.mean(stored)), stored


def group_rows(model, st, flag, thr):
    rows = []
    y = st.y
    for dim in DIMS[st.name]:
        for val, g in st.meta.groupby(dim).groups.items():
            i = np.asarray(g)
            n1, n0 = int(y[i].sum()), int((y[i] == 0).sum())
            fn, fp = int(((y[i] == 1) & ~flag[i]).sum()), int(((y[i] == 0) & flag[i]).sum())
            rows.append({"model": model, "set": st.name, "dimension": dim, "value": val, "n_injected": n1,
                         "n_clean": n0, "FN": fn, "FN_rate": fn / n1 if n1 else None, "FP": fp,
                         "FP_rate": fp / n0 if n0 else None, "threshold": thr})
    return rows


def examples(model, st, score, flag, texts):
    rng = np.random.default_rng(0)
    out = []
    for kind, mask in (("FN", (st.y == 1) & ~flag), ("FP", (st.y == 0) & flag)):
        by = st.meta.row_type.to_numpy() if st.name == "v4 test" else np.array(["(all)"] * len(st.y))
        for rt in sorted(set(by[mask])):
            idx = np.flatnonzero(mask & (by == rt))
            idx = idx[np.argsort(st.meta.row_key.to_numpy()[idx])]
            pick = rng.choice(idx, size=min(N_EXAMPLES, len(idx)), replace=False)
            for i in sorted(pick):
                m = st.meta.iloc[i]
                t = str(texts[m.row_key])
                out.append({"model": model, "set": st.name, "error": kind, "row_type": m.row_type,
                            "n_errors_of_this_type": int(len(idx)), "row_key": m.row_key,
                            "score": float(score[i]), "source": m.source,
                            **{k: m[k] for k in DIMS[st.name] if k not in ("row_type", "source")},
                            "text_first_200_chars": t[:CUT].replace("\n", "\\n") + ("..." if len(t) > CUT else "")})
    return out


def flag_rates(runs):
    rows = []
    for model, rs in runs.items():
        for s in ("ambiguous", "enron_clean_extra"):
            for t, k in (("1%", "flag_rate_at_1pct_threshold"), ("5%", "flag_rate_at_5pct_threshold")):
                v = [r["metrics"]["false_alarms"][s][k]["point"] for r in rs]
                rows.append({"model": model, "set": s, "threshold": f"calibrated {t}", "n_rows":
                             rs[0]["metrics"]["false_alarms"][s]["n_rows"], "n_runs": len(rs), "mean": np.mean(v),
                             "min": np.min(v), "max": np.max(v)})
    return rows


def main():
    runs = C.load_runs()
    stacks = C.build_stacks(runs, SETS, v3=False)
    texts = {}
    for s in SETS:
        d = C.D.load_set("test") if s == "v4 test" else C.D.load_set(s)
        texts.update(zip(d.row_key, d.text))
    texts.update(zip(*[C.D.load_set("AD-Clean")[c] for c in ("row_key", "text")]))
    groups, ex, info = [], [], {}
    for model in ("M3", "M0"):
        thr, stored_mean, stored = model_scores_and_threshold(runs, model)
        info[model] = {"threshold_used": thr, "stored_thresholds": stored, "stored_mean": stored_mean,
                       "score": "mean of runs" if len(stored) > 1 else "single run"}
        for st in stacks.values():
            score = st.S[model].mean(axis=0)
            flag = score >= thr
            groups += group_rows(model, st, flag, thr)
            ex += examples(model, st, score, flag, texts)
            c = C.confusion(st.y, score, thr)
            info[model].setdefault("confusion", {})[st.name] = c
    fr = flag_rates(runs)
    C.write_csv(pd.DataFrame(groups), C.OUT / "errors_by_group.csv")
    C.write_csv(pd.DataFrame(ex), C.OUT / "errors_examples.csv")
    C.write_csv(pd.DataFrame(fr), C.OUT / "flag_rates.csv")
    C.write_json(C.clean({"threshold": "calibrated 1% FPR", "models": info, "flag_rates": fr}),
                 C.OUT / "errors.json")
    print(info["M3"]["threshold_used"], info["M3"]["stored_mean"], info["M0"]["threshold_used"])
    print(pd.DataFrame(ex).groupby(["model", "set", "error"]).size())


if __name__ == "__main__":
    main()
