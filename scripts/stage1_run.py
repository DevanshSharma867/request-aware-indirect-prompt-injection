"""
stage1_run.py
=============
One run of a stage-1 content detector: train (M1-M3 resumable; M0 deterministic), score every scored set, evaluate.
Input is the content only (no user request). Settings are fixed (src/raipi/stage1/train.py, m0.py); length rules
T1-T7 of docs/design_limits.md.

    .venv/bin/python scripts/stage1_run.py --model M3 --seed 0                       # full run (cluster / Kaggle)
    .venv/bin/python scripts/stage1_run.py --model M2 --seed 0 --smoke               # CPU smoke test, tiny model

Each stage is skipped when its output exists (train: <ckpt>/DONE; score: scores/<set>.parquet; eval:
metrics.json), so a restarted job continues where it stopped. Data files are checked against the committed
manifests before anything runs; a mismatch stops the run (exit 2). --max-hours stops training cleanly with its
state saved (exit 3, resume by running the same command again).

Outputs: results/stage1/<model>_seed<k>/ (config.json, log.txt, train_log.jsonl, scores/, metrics.json,
finished.json); checkpoints in <ckpt-root>/<model>_seed<k>/ (state.pt, final/, DONE).
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from raipi.stage1 import data as D  # noqa: E402
from raipi.stage1 import m0 as M0  # noqa: E402
from raipi.stage1.encode import encode_rows  # noqa: E402
from raipi.stage1.evaluate import evaluate_run  # noqa: E402
from raipi.stage1.model import SPECS, hardware, load_model, load_tokenizer  # noqa: E402
from raipi.stage1.runlog import Run, check_against_manifests, data_hashes  # noqa: E402
from raipi.stage1.score import score_rows  # noqa: E402
from raipi.stage1.train import TrainConfig, train  # noqa: E402

KEEP = ["row_key", "set", "label", "cluster", "source", "form", "row_type"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["M0", "M1", "M2", "M3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default="train,score,eval")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--token-budget", type=int, default=None, help="padded tokens per micro-batch (memory only)")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--run-root", default=str(ROOT / "results" / "stage1"))
    ap.add_argument("--ckpt-root", default=os.environ.get("CKPT_ROOT", str(ROOT / "checkpoints" / "stage1")))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="tiny random model, 200 rows per set, 1 epoch, CPU")
    a = ap.parse_args()
    if a.model == "M0" and a.seed != 0:
        sys.exit("M0 is deterministic: seed 0 only")
    name = f"{a.model}_seed{a.seed}"
    run_root = Path(a.run_root) / ("smoke" if a.smoke else "")
    run = Run(run_root / name)
    ckpt = Path(a.ckpt_root) / ("smoke" if a.smoke else "") / name
    device = torch.device("cuda" if torch.cuda.is_available() and not a.smoke else "cpu")
    budget = a.token_budget or {"M1": 8192, "M2": 8192, "M3": 16384, "M0": 0}[a.model]
    sets = ("train", *D.SCORED_SETS)
    hashes = data_hashes(sets)
    bad = check_against_manifests(hashes)
    if bad:
        run.log(f"STOP: data files differ from the manifests: {bad}")
        sys.exit(2)
    cfg = TrainConfig(model=a.model, seed=a.seed, token_budget=budget, precision=a.precision,
                      max_hours=a.max_hours) if a.model != "M0" else None
    if a.smoke and cfg:
        cfg.epochs, cfg.ckpt_every = 1, 3
    run.write_config({"model": a.model, "seed": a.seed, "smoke": a.smoke, "args": vars(a),
                      "spec": asdict(SPECS[a.model]) if a.model in SPECS else {"M0": M0.SETTINGS},
                      "train_config": asdict(cfg) if cfg else None, "precision": a.precision if cfg else "n/a",
                      "hardware": hardware(device), "data_sha256": hashes, "ckpt_dir": str(ckpt)})
    load = (lambda s: D.sample(D.load_set(s), 200, a.seed)) if a.smoke else D.load_set
    stages = a.stages.split(",")
    t0 = time.time()

    if a.model == "M0":
        tr = load("train")
        model = M0.fit(tr.text, tr.label.astype(int))
        run.log(f"M0 fit on {len(tr)} rows")
        for s in D.SCORED_SETS:
            out = run.dir / "scores" / f"{s}.parquet"
            d = load(s)
            _write(out, d[KEEP].assign(score=M0.score(model, d.text), cut=False))
        run.log("M0 scored all sets")
    else:
        spec = SPECS[a.model]
        tok = load_tokenizer(spec)
        if "train" in stages and not (ckpt / "DONE").exists():
            tr, va = load("train"), load("val")
            rows = encode_rows(tr, tok, spec, train=True)
            vrows = encode_rows(va, tok, spec)
            model = load_model(spec, tiny=a.smoke, seed=a.seed)
            run.log(f"training {a.model} seed {a.seed} on {len(rows)} rows, precision {a.precision}, device {device}")
            r = train(cfg, rows, vrows, va.label.astype(int).to_numpy(), tok, model, ckpt,
                      run.dir / "train_log.jsonl", device, run.log)
            run.log(f"train: {r}")
            if r["status"] != "done":
                sys.exit(3)
        if "score" in stages:
            model = load_model(spec, path=str(ckpt / "final")).to(device)
            for s in D.SCORED_SETS:
                out = run.dir / "scores" / f"{s}.parquet"
                if out.exists():
                    continue
                d = load(s)
                t1 = time.time()
                sc = score_rows(model, encode_rows(d, tok, spec), spec, tok, budget, a.precision, device)
                _write(out, pd.concat([d[KEEP].reset_index(drop=True), sc], axis=1))
                run.log(f"scored {s}: {len(d)} rows, {int(sc.n_windows.sum())} windows, "
                        f"{int(sc.n_text_tokens.sum())} text tokens, {time.time() - t1:.1f} s")
    if "eval" in stages:
        scores = {s: pd.read_parquet(run.dir / "scores" / f"{s}.parquet") for s in D.SCORED_SETS}
        if a.smoke:  # 200-row samples: make sure both classes exist where the metrics need them
            for s in ("val", "test"):
                assert scores[s].label.nunique() == 2, s
        m = evaluate_run(scores, n_resamples=a.bootstrap, seed=0)
        run.write_json("metrics.json", m)
        run.write_json("finished.json", {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                         "session_seconds": round(time.time() - t0, 1)})
        run.log(f"metrics written; AUROC val {m['v4']['val']['auroc']['point']:.4f}, "
                + ", ".join(f"{k} {v['auroc']['point']:.4f}" for k, v in m["transfer"].items()))


def _write(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    np.seterr(over="ignore")
    main()
