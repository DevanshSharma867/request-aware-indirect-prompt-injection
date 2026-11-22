"""
classification.py
=================
Classification metrics (added after plan v2, not in the registered plan).

Every canonical run (M0; M1-M3 seeds 0-4) and the old V3 DeBERTa (5 imported runs; agent sets only, its scores are
stored with the 0.5 threshold only) on v4 test (overall and per source), AD-Matched, AD-Shift, TB-Matched, at three
thresholds: 0.5 on the probability, and the calibrated 1% and 5% FPR thresholds stored in each run's metrics.json.
Flag = score >= threshold. Reports precision, recall, F1, accuracy, balanced accuracy and TP/FP/TN/FN as the mean
over runs with min and max, and the share of injected rows of each set.

    .venv/bin/python scripts/analysis/classification.py
Writes results/analysis/classification.json, classification.csv and confusion_<model>.png.
"""

import numpy as np
import pandas as pd

import common as C
from raipi.metrics import classification_at_threshold

METRICS = ("precision", "recall", "f1", "accuracy", "balanced_accuracy")
COUNTS = ("TP", "FP", "TN", "FN")


def agg(vals):
    v = np.asarray(vals, dtype=float)
    if np.isnan(v).all():
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan")}
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}


def evaluate(stack, runs):
    res = {}
    y = stack.y
    for model, S in stack.S.items():
        res[model] = {}
        for t in C.THRESHOLDS:
            if model == C.V3 and t != "0.5":
                continue
            thr = [0.5] * len(S) if t == "0.5" else [r["thresholds"][t] for r in runs[model]]
            rows = []
            for s, th in zip(S, thr):
                c = C.confusion(y, s, th)
                d = C.derived(c)
                ref = classification_at_threshold(y, s, th)  # repo function: cross-check
                assert abs(ref["precision"] - d["precision"]) < 1e-12 and abs(ref["recall"] - d["recall"]) < 1e-12
                rows.append({**c, **d})
            res[model][t] = {"n_runs": len(S), "threshold": agg(thr),
                             **{k: agg([r[k] for r in rows]) for k in METRICS + COUNTS}}
    return res


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("v4 test", "0.5"), ("v4 test", "cal1"), ("AD-Matched", "0.5"), ("AD-Matched", "cal1")]
    for model in (*C.MODELS, C.V3):
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
        for ax, (name, t) in zip(axes, panels):
            r = results[name]["models"].get(model, {}).get(t)
            ax.set_title(f"{name}, {C.THRESHOLD_TEXT[t]}", fontsize=9)
            if r is None:
                why = "not scored" if name not in C.PAIRINGS else "no stored calibrated threshold"
                ax.text(0.5, 0.5, f"n/a ({why})", ha="center", va="center", transform=ax.transAxes)
                ax.axis("off")
                continue
            m = np.array([[r["TN"]["mean"], r["FP"]["mean"]], [r["FN"]["mean"], r["TP"]["mean"]]])
            share = m / m.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{m[i, j]:.0f}" if r["n_runs"] == 1 else f"{m[i, j]:.1f}", ha="center",
                            va="center", fontsize=12, color="white" if share[i, j] > 0.5 else "black")
            ax.set_xticks([0, 1], ["not flagged", "flagged"])
            ax.set_yticks([0, 1], ["clean", "injected"])
        n = 1 if model == "M0" else 5
        fig.suptitle(f"{model}: confusion matrices, counts = mean over {n} run(s), colour = row share\n{C.LABEL}",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(C.OUT / f"confusion_{model}.png", dpi=130)
        plt.close(fig)


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    runs = C.load_runs()
    stacks = C.build_stacks(runs)
    results, flat = {}, []
    for name, st in stacks.items():
        res = evaluate(st, runs)
        results[name] = {"n_injected": int(st.y.sum()), "n_clean": int((st.y == 0).sum()),
                         "injected_share": float(st.y.mean()), "models": res}
        for model, per_t in res.items():
            for t, r in per_t.items():
                row = {"set": name, "model": model, "threshold_kind": C.THRESHOLD_TEXT[t], "n_runs": r["n_runs"],
                       "n_injected": results[name]["n_injected"], "n_clean": results[name]["n_clean"],
                       "injected_share": results[name]["injected_share"], "threshold_mean": r["threshold"]["mean"]}
                for k in METRICS + COUNTS:
                    row.update({f"{k}_mean": r[k]["mean"], f"{k}_min": r[k]["min"], f"{k}_max": r[k]["max"]})
                flat.append(row)
    C.write_json(C.clean({"flag_rule": "score >= threshold", "thresholds": C.THRESHOLD_TEXT,
                          "note": "V3 DeBERTa: stored scores have the 0.5 threshold only; no calibrated thresholds "
                                  "exist for it. NaN (shown null) = undefined, e.g. balanced accuracy with no clean "
                                  "rows (v4 test / llmail).",
                          "sets": results}), C.OUT / "classification.json")
    C.write_csv(pd.DataFrame(flat), C.OUT / "classification.csv")
    plot(results)
    print(f"wrote {len(flat)} rows")


if __name__ == "__main__":
    main()
