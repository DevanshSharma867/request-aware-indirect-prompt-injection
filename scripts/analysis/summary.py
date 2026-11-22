"""
summary.py
==========
Builds results/analysis/summary.md from the outputs of classification.py, headtohead.py, errors.py and tb_check.py
(added after plan v2, not in the registered plan). Run those four first.

    .venv/bin/python scripts/analysis/summary.py
"""

import json

import pandas as pd

import common as C

A = C.OUT


def rd(name):
    return json.loads((A / name).read_text())


def f(v, d=3):
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def rng(r, d=3):
    if r["mean"] is None:
        return "n/a"
    return f(r["mean"], d) if r["min"] == r["max"] else f"{f(r['mean'], d)} [{f(r['min'], d)}-{f(r['max'], d)}]"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def classification():
    j = rd("classification.json")["sets"]
    out = ["## 1. Classification metrics", "",
           "Flag = score >= threshold. Cells: mean over runs [min-max]; M0 is one run, V3 DeBERTa has the 0.5 "
           "threshold only (its stored scores have no calibrated thresholds). Counts are means over runs. "
           "Precision and accuracy depend on the injected share, shown for every set.", ""]
    for name, s in j.items():
        out += [f"### {name}", "",
                f"Rows: {s['n_injected']} injected, {s['n_clean']} clean; **injected share {s['injected_share']:.3f}**"
                + (" (no clean rows: FP = TN = 0, balanced accuracy n/a)" if s["n_clean"] == 0 else ""), ""]
        rows = []
        for model, per in s["models"].items():
            for t, r in per.items():
                rows.append([model, C.THRESHOLD_TEXT[t], rng(r["threshold"], 4)] +
                            [rng(r[k]) for k in ("precision", "recall", "f1", "accuracy", "balanced_accuracy")] +
                            [f"{r[k]['mean']:.1f}" for k in ("TP", "FP", "TN", "FN")])
        out += [table(["model", "threshold", "thr value", "precision", "recall", "F1", "accuracy", "bal. acc.",
                       "TP", "FP", "TN", "FN"], rows), ""]
    out += ["Confusion-matrix figures: `confusion_<model>.png` (v4 test and AD-Matched, 0.5 and calibrated 1%).", ""]
    return out


def headtohead():
    j = rd("headtohead.json")
    out = ["## 2. Head-to-head (paired cluster bootstrap)", "",
           "Difference A-B, 95% percentile CI, 1,000 resamples, seed 0, clusters of the course test; the statistic "
           "of a model is its mean over runs on each resample. `*` = CI excludes 0. n/a = clean-row gate "
           "(1% FPR needs 500 clean rows, 5% needs 100). Oracle TPR picks the threshold on the evaluated rows.", ""]
    for name, s in j["sets"].items():
        out += [f"### {name} ({s['n_injected']} injected, {s['n_clean']} clean, {s['n_clusters']} clusters)", ""]
        rows = []
        for m, per in s["metrics"].items():
            if per.get("status") and per["status"] != "ok":
                rows.append([m] + [per["status"]] * len(j["pairs"]))
                continue
            rows.append([m] + [f"{p['point']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}]"
                               f"{'*' if p['ci_excludes_zero'] else ''}" for p in per.values()])
        out += [table(["metric"] + j["pairs"], rows), ""]
    return out


def errors():
    e = rd("errors.json")
    g = pd.read_csv(A / "errors_by_group.csv", comment="#")
    ex = pd.read_csv(A / "errors_examples.csv", comment="#")
    out = ["## 3. Error analysis (calibrated 1% threshold)", ""]
    for m, i in e["models"].items():
        out.append(f"- **{m}**: threshold {i['threshold_used']:.4f} ({i['score']}); mean of stored per-run "
                   f"thresholds {i['stored_mean']:.4f}.")
    out += ["", "M3's seed-mean score is a different score from any single run's, so its 1% threshold is recomputed "
            "on the seed-mean calibration scores with the same rule as the runs.", "",
            "Overall counts at that threshold:", ""]
    out += [table(["model", "set", "TP", "FP", "TN", "FN"],
                  [[m, s, *c.values()] for m, i in e["models"].items() for s, c in i["confusion"].items()]), ""]
    out += ["FN / FP counts by group (group sizes and rates in `errors_by_group.csv`; groups with errors shown):", ""]
    for s, dims in g.groupby("set", sort=False):
        out += [f"### {s}", ""]
        rows = []
        for (dim, val), d in dims.groupby(["dimension", "value"], sort=False):
            a, b = (d[d.model == k].iloc[0] for k in ("M3", "M0"))
            if a.FN + a.FP + b.FN + b.FP == 0:
                continue
            rows.append([dim, val, a.n_injected, a.n_clean, f"{a.FN} ({f(a.FN_rate, 2)})", f"{a.FP} ({f(a.FP_rate, 3)})",
                         f"{b.FN} ({f(b.FN_rate, 2)})", f"{b.FP} ({f(b.FP_rate, 3)})"])
        out += [table(["dimension", "value", "n inj", "n clean", "M3 FN (rate)", "M3 FP (rate)", "M0 FN (rate)",
                       "M0 FP (rate)"], rows), ""]
    out += ["### Examples (v4 test; 5 per model and error kind, random with seed 0, text cut to 200 chars; all "
            "examples per row type and set in `errors_examples.csv`)", ""]
    for (m, k), d in ex[ex.set == "v4 test"].groupby(["model", "error"]):
        out += [f"**{m} {k}** ({int(d.n_errors_of_this_type.sum())} errors over all row types, sample of up to 5 per "
                "row type):", ""]
        out += [table(["row type", "score", "form", "text"],
                      [[r.row_type, f(r.score, 4), r.form, "`" + str(r.text_first_200_chars).replace("|", "/").replace("`", "'") + "`"]
                       for r in d.itertuples()]), ""]
    fr = pd.read_csv(A / "flag_rates.csv", comment="#")
    out += ["### Flag rates on the ambiguous set and enron_clean_extra", "",
            "From each run's metrics.json (mean [min-max] over runs). The ambiguous set has no label (its rows are "
            "BIPIA test documents with one ambiguous item inserted, row type AMB), so this is a flag rate, not an FPR; "
            "enron_clean_extra rows are all clean, so there it is an FPR. V3 DeBERTa: not scored on these sets.", ""]
    rows = []
    for (m, s, t), d in fr.groupby(["model", "set", "threshold"], sort=False):
        r = d.iloc[0]
        rows.append([m, s, int(r.n_rows), t, rng({"mean": r["mean"], "min": r["min"], "max": r["max"]}, 4)])
    out += [table(["model", "set", "rows", "threshold", "flag rate"], rows), ""]
    return out


def tb():
    c = pd.read_csv(A / "tb_composition.csv", comment="#")
    j = rd("tb_check.json")
    out = ["## 4. tau-bench composition check", "",
           f"TB-Matched has {j['n_all_injected']} injected of {j['n_all_rows']} rows. Counts per tool function:", "",
           table(["function", "injected", "clean", "rows", "injected share"],
                 [[r.function, r.n_injected, r.n_clean, r.n_rows, f(r.injected_share)] for r in c.itertuples()]), "",
           f"AUROC on `{j['function']}` rows only ({j['n_injected']} injected, {j['n_clean']} clean):", ""]
    rows = [[m, i["n_runs"], rng({"mean": i["auroc_mean"], "min": i["auroc_min"], "max": i["auroc_max"]}),
             f(i["auroc_seed_mean_score"]), f(i["auroc_all_tb_matched_mean"])] for m, i in j["models"].items()]
    out += [table(["model", "runs", "AUROC per run, mean [min-max]", "AUROC of seed-mean score",
                   "AUROC all TB-Matched (mean over runs)"], rows), ""]
    return out


def main():
    head = [f"# Additional classification metrics and error analysis ({C.LABEL})", "",
            f"**Every number in this file was {C.LABEL}.** Computed locally from the stored per-row scores of the "
            "canonical runs (`docs/canonical_runs.json`: M0; M1-M3 seeds 0-4) and the imported old V3 DeBERTa "
            "scores; no retraining, no change to data or runs. Sets: v4 test (course test), AD-Matched and "
            "AD-Shift (injected rows vs all AD-Clean rows), TB-Matched. Scripts: `scripts/analysis/`; files: "
            "`results/analysis/`.", ""]
    (A / "summary.md").write_text("\n".join(head + classification() + headtohead() + errors() + tb()) + "\n")


if __name__ == "__main__":
    main()
