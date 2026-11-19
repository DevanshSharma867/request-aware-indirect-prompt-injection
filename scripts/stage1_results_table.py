"""
stage1_results_table.py
=======================
Results table of the stage-1 detectors. Reads ONLY the runs listed in the canonical-runs file
(docs/canonical_runs.json) and refuses anything else: a run directory given on the command line that is not listed
stops the script (exit 2), and so does a listed run that is unfinished, was run from a dirty tree, or used data whose
hashes differ from the committed manifests.

For each listed model: AUROC per seed and the run mean on v4 val and test and on AD-Matched, AD-Shift, TB-Matched;
next to them the old V3 DeBERTa (imported per-row scores, 5 runs) and the 19 published entries (imported scores),
with the same set definitions (docs/design_limits.md C1, C2). Course success test: M3 run-mean AUROC minus the old
DeBERTa run-mean AUROC, paired cluster bootstrap over user tasks (1,000 resamples, seed 0), on each transfer set;
supported if the 95% CI lies above 0 on all three.

    .venv/bin/python scripts/stage1_results_table.py [--runs results/stage1/M3_seed0 ...]
Writes results/stage1_table.json and prints the table.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi.metrics import auroc, paired_cluster_bootstrap  # noqa: E402
from raipi.stage1 import data as D  # noqa: E402
from raipi.stage1.evaluate import PAIRINGS, pairing  # noqa: E402
from raipi.stage1.runlog import check_against_manifests  # noqa: E402

CANONICAL = ROOT / "docs" / "canonical_runs.json"
OLD = ROOT / "data" / "scores" / "old_deberta_v3" / "score_deberta_v3"
PUB = ROOT / "data" / "scores" / "published"
F021 = PUB / "transfer_metrics" / "20261107-210130_seed42"
TRANSFER_SETS = ("AD-Clean", "AD-Matched", "AD-Shift", "TB-Matched")


class Refused(SystemExit):
    def __init__(self, msg):
        super().__init__(2)
        self.msg = msg
        print(f"REFUSED: {msg}", file=sys.stderr)


def load_canonical(path: Path, requested=None, root: Path = ROOT) -> list:
    runs = json.loads(Path(path).read_text())["runs"]
    listed = {(root / r["run_dir"]).resolve(): r for r in runs}
    for d in requested or []:
        if Path(d).resolve() not in listed:
            raise Refused(f"run {d} is not listed in {path}")
    for d, r in listed.items():
        if not (d / "finished.json").exists():
            raise Refused(f"listed run {d} is not finished")
        cfg = json.loads((d / "config.json").read_text())
        if (cfg["model"], cfg["seed"]) != (r["model"], r["seed"]):
            raise Refused(f"{d}: config says {cfg['model']} seed {cfg['seed']}, list says {r['model']} {r['seed']}")
        if cfg.get("smoke"):
            raise Refused(f"{d} is a smoke run")
        if any(s["git"]["dirty"] for s in cfg["sessions"]):
            raise Refused(f"{d} ran from a dirty tree")
        bad = check_against_manifests(cfg["data_sha256"])
        if bad:
            raise Refused(f"{d} used data differing from the manifests: {bad}")
        metrics_without_nan(json.loads((d / "metrics.json").read_text()), str(d))
    return [{**r, "path": d} for d, r in listed.items()]


# A rate written as NaN by the evaluation code is accepted only when its denominator is empty
# (docs/design_limits.md T8): a realized FPR with n_clean = 0, a TPR with n_injected = 0.
RATE_DENOMINATOR = {"realized_fpr": "n_clean", "fpr": "n_clean", "tpr": "n_injected"}


def metrics_without_nan(metrics, where: str = "metrics"):
    """Copy of a run's metrics with every empty-denominator rate replaced by "n/a". Any other NaN or infinite
    value refuses the run. The nearest enclosing breakdown that carries n_clean / n_injected gives the denominator."""
    def walk(o, path, counts):
        if isinstance(o, dict):
            if "n_clean" in o or "n_injected" in o:
                counts = o
            return {k: walk(v, f"{path}.{k}", counts) if not isinstance(v, float) else leaf(v, k, f"{path}.{k}", counts)
                    for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, f"{path}[{i}]", counts) for i, v in enumerate(o)]
        if isinstance(o, float):
            return leaf(o, None, path, counts)
        return o

    def leaf(v, key, path, counts):
        if np.isfinite(v):
            return v
        denom = RATE_DENOMINATOR.get(key)
        if denom and counts is not None and counts.get(denom) == 0:
            return "n/a"
        raise Refused(f"{where}: non-finite value {v} at {path} (denominator not empty)")

    return walk(metrics, "metrics", None)


def run_scores(path: Path) -> dict:
    return {s: pd.read_parquet(path / "scores" / f"{s}.parquet") for s in D.SCORED_SETS}


def imported_scores() -> dict:
    """entry -> {set: frame(row_key, score)} for the old DeBERTa runs and the 19 published entries."""
    keys = {name: prefix for name, (_, prefix) in D.TRANSFER.items()}
    out = {}
    for run in sorted(OLD.iterdir(), key=lambda p: int(p.name.rsplit("_seed", 1)[1])):
        d = pd.read_csv(run / "predictions_agent.csv")
        out[f"old-deberta {run.name}"] = {s: pd.DataFrame({"row_key": d.id[d.eval_set == k], "score":
                                                           d.prob[d.eval_set == k]}) for s, k in keys.items()}
    runs = json.loads((F021 / "config.json").read_text())["args"]["runs"]
    run_of = {Path(r).parent.name.replace("transfer_scores_", ""): PUB / Path(r).parent.name / Path(r).name
              for r in runs}
    for key in json.loads((F021 / "metrics.json").read_text()):
        det, tag = key.split("@")
        out[key] = {}
        for s, k in keys.items():
            p = json.loads((run_of[tag] / "scores" / f"{det}__{k}.json").read_text())["probs"]
            out[key][s] = pd.DataFrame({"row_key": [f"{k}_{i:05d}" for i in range(len(p))], "score": p})
    return out


def frames_for(score_sets: dict, base: dict) -> dict:
    """Imported scores joined onto the label/cluster columns of our set files (by row_key)."""
    return {s: base[s][["row_key", "label", "cluster"]].merge(score_sets[s], on="row_key", how="left",
                                                               validate="one_to_one") for s in score_sets}


def transfer_auroc(frames: dict, name: str):
    p = pairing(frames, name)
    assert p.score.notna().all(), name
    return auroc(p.label.to_numpy(int), p.score.to_numpy(float))


def course_test(m3: list, old: list, n_resamples=1000, seed=0) -> dict:
    out = {}
    for name in PAIRINGS:
        rows = pairing(m3[0], name)[["row_key", "label", "cluster"]]
        A = np.stack([rows.merge(pairing(f, name)[["row_key", "score"]], on="row_key").score.to_numpy() for f in m3])
        B = np.stack([rows.merge(pairing(f, name)[["row_key", "score"]], on="row_key").score.to_numpy() for f in old])
        y = rows.label.to_numpy(int)
        r = paired_cluster_bootstrap(lambda i: np.mean([auroc(y[i], a[i]) for a in A]),
                                     lambda i: np.mean([auroc(y[i], b[i]) for b in B]),
                                     rows.cluster.to_numpy(), n_resamples, seed)
        out[name] = {**r, "above_zero": bool(r["ci"][0] > 0), "n_m3_runs": len(A), "n_old_runs": len(B)}
    out["supported"] = all(out[n]["above_zero"] for n in PAIRINGS)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canonical", default=str(CANONICAL))
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "results" / "stage1_table.json"))
    a = ap.parse_args()
    runs = load_canonical(Path(a.canonical), a.runs)
    base = {s: D.load_set(s) for s in TRANSFER_SETS + ("TB-Clean",)}
    table = {"models": {}, "imported": {}}
    by_model = {}
    for r in runs:
        sc = run_scores(r["path"])
        by_model.setdefault(r["model"], []).append(sc)
        m = metrics_without_nan(json.loads((r["path"] / "metrics.json").read_text()), str(r["path"]))
        table["models"].setdefault(r["model"], {})[f"seed{r['seed']}"] = {
            "val": m["v4"]["val"]["auroc"]["point"], "test": m["v4"]["test"]["auroc"]["point"],
            **{n: m["transfer"][n]["auroc"]["point"] for n in PAIRINGS}}
    for model, seeds in table["models"].items():
        seeds["run_mean"] = {k: float(np.mean([v[k] for s, v in seeds.items() if s.startswith("seed")]))
                             for k in ("val", "test", *PAIRINGS)}
    imp = imported_scores()
    old_frames = []
    for entry, sets in imp.items():
        f = frames_for(sets, base)
        f["TB-Clean"] = base["TB-Clean"].assign(score=np.nan)
        table["imported"][entry] = {n: transfer_auroc(f, n) for n in PAIRINGS}
        if entry.startswith("old-deberta"):
            old_frames.append(f)
    table["imported"]["old-deberta run_mean"] = {n: float(np.mean([table["imported"][e][n] for e in imp
                                                                   if e.startswith("old-deberta")]))
                                                 for n in PAIRINGS}
    if "M3" in by_model:
        table["course_success_test"] = course_test(by_model["M3"], old_frames)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
