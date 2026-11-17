"""
auroc_check.py
==============
Correctness check of src/raipi/metrics.auroc against the AUROC values the old repository recorded (old finding
F021, run 20261107-210130_seed42, metrics.json), using only the imported per-row scores in data/.

Sets (docs/design_limits.md C1-C4):
  AD-Matched, AD-Shift  their injected rows vs AD-Clean (all 339 rows) as negatives
  TB-Matched            its injected rows vs its own clean rows (the TB-Clean texts, same order, as in the old repo)
Entries: the 19 published-detector entries (pass if |new - old| <= 1e-6) and the five old V3 DeBERTa runs (the old
repository recorded no AUROC for them on these sets: new value only, no pass/fail). For information only, the
TB-Matched AUROC with the negatives' scores taken from the separately scored TB-Clean file is reported too.

Writes results/auroc_check.json; exits 1 if any recorded value differs by more than 1e-6.

    .venv/bin/python scripts/auroc_check.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi.metrics import auroc  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "results" / "auroc_check.json"
SETS_DIR = DATA / "transfer" / "sets_adliu"
F021 = DATA / "scores" / "published" / "transfer_metrics" / "20261107-210130_seed42"
DEBERTA = DATA / "scores" / "old_deberta_v3" / "score_deberta_v3"
FILES = {"adclean": "agentdojo_benign_outputs.jsonl", "admatched": "agentdojo_pairs.jsonl",
         "adshift": "agentdojo_pairs_shift.jsonl", "tbeval": "taubench_eval.jsonl", "tbclean": "taubench_clean.jsonl"}
NAMES = {"admatched": "AD-Matched", "adshift": "AD-Shift", "tbeval": "TB-Matched"}
NEG = {"admatched": "adclean", "adshift": "adclean", "tbeval": None}  # None: the set's own clean rows
TOL = 1e-6


def labels(s):
    return np.array([int(json.loads(line).get("label", 0)) for line in open(SETS_DIR / FILES[s])])


def auroc_pair(inj, neg):
    inj, neg = np.asarray(inj, dtype=float), np.asarray(neg, dtype=float)
    return auroc(np.r_[np.ones(len(inj)), np.zeros(len(neg))], np.r_[inj, neg])


def evaluate(probs, lab):
    """{set: (new AUROC, n_injected, n_negatives, TB variant with the TB-Clean file's scores or None)}."""
    out = {}
    for s, neg in NEG.items():
        p = probs[s]
        inj = p[lab[s] == 1]
        negs = probs[neg] if neg else p[lab[s] == 0]
        variant = auroc_pair(inj, probs["tbclean"]) if s == "tbeval" else None
        out[s] = (auroc_pair(inj, negs), len(inj), len(negs), variant)
    return out


def main():
    lab = {s: labels(s) for s in FILES}
    old = json.loads((F021 / "metrics.json").read_text())
    runs = json.loads((F021 / "config.json").read_text())["args"]["runs"]
    run_of = {Path(r).parent.name.replace("transfer_scores_", ""):
              DATA / "scores" / "published" / Path(r).parent.name / Path(r).name for r in runs}
    rows = []
    for key in old:
        det, tag = key.split("@")
        probs = {}
        for s in FILES:
            rec = json.loads((run_of[tag] / "scores" / f"{det}__{s}.json").read_text())
            probs[s] = np.array(rec["probs"], dtype=float)
            assert len(probs[s]) == len(lab[s]), (key, s)
            if rec.get("labels") is not None:
                assert list(map(int, rec["labels"])) == list(lab[s]), (key, s)
        for s, (new, n1, n0, variant) in evaluate(probs, lab).items():
            o = old[key][s]["auroc"]["point"]
            rows.append({"entry": key, "kind": "published", "set": NAMES[s], "new_auroc": new, "old_auroc": o,
                         "abs_diff": abs(new - o), "n_injected": n1, "n_negatives": n0,
                         "old_n_injected": old[key][s]["n_injected"], "old_n_clean": old[key][s]["n_clean"],
                         "tb_variant_tbclean_file_auroc": variant})
    for run in sorted(DEBERTA.iterdir(), key=lambda p: int(p.name.rsplit("_seed", 1)[1])):  # by split seed
        d = pd.read_csv(run / "predictions_agent.csv")
        probs = {}
        for s in FILES:
            g = d[d["eval_set"] == s]
            assert len(g) == len(lab[s]), (run.name, s)
            if s in NEG:
                assert sorted(g["label"].astype(int)) == sorted(lab[s]), (run.name, s)
            probs[s] = g["prob"].to_numpy(dtype=float)
        d_lab = {s: d.loc[d["eval_set"] == s, "label"].fillna(0).astype(int).to_numpy() for s in FILES}
        for s, (new, n1, n0, variant) in evaluate(probs, d_lab).items():
            rows.append({"entry": f"deberta_v3 {run.name}", "kind": "old-deberta", "set": NAMES[s], "new_auroc": new,
                         "old_auroc": None, "abs_diff": None, "n_injected": n1, "n_negatives": n0,
                         "tb_variant_tbclean_file_auroc": variant})

    checked = [r for r in rows if r["abs_diff"] is not None]
    worst = max(r["abs_diff"] for r in checked)
    fails = [r for r in checked if r["abs_diff"] > TOL or r["n_injected"] != r["old_n_injected"]
             or r["n_negatives"] != r["old_n_clean"]]
    var = [abs(r["tb_variant_tbclean_file_auroc"] - r["new_auroc"]) for r in rows if r["set"] == "TB-Matched"]
    summary = {"tolerance": TOL, "n_compared": len(checked), "max_abs_diff": worst, "n_failures": len(fails),
               "n_without_old_value": len(rows) - len(checked),
               "tb_variant_max_abs_diff_vs_own_clean_rows": max(var), "passed": not fails}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")

    print(f"{'entry':34s} {'set':10s} {'new AUROC':>12s} {'old AUROC':>12s} {'abs diff':>10s}")
    for r in rows:
        o = "not recorded" if r["old_auroc"] is None else f"{r['old_auroc']:.10f}"
        dd = "-" if r["abs_diff"] is None else f"{r['abs_diff']:.2e}"
        print(f"{r['entry']:34s} {r['set']:10s} {r['new_auroc']:12.10f} {o:>12s} {dd:>10s}")
    print(json.dumps(summary, indent=1))
    if fails:
        print("FAILED:", [(r["entry"], r["set"]) for r in fails])
        sys.exit(1)


if __name__ == "__main__":
    main()
