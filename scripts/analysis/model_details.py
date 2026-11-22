"""
model_details.py
================
Model details table from the code and run configs (added after plan v2, not in the registered plan).

M0: settings of src/raipi/stage1/m0.py; vocabulary size = the TF-IDF vocabulary fitted on v4 train with those
settings (deterministic; the same fit the M0 run made; only the vectorizer is fitted here).
M1-M3: checkpoint name and revision and the length setup from src/raipi/stage1/model.py (SPECS); training settings
from each run's config.json (train_config); layers, hidden size, attention heads from the model config in the local
Hugging Face cache (offline); parameter count of the single-logit classifier built from that config (random weights:
the count does not depend on them). Optimizer, schedule and loss as implemented in src/raipi/stage1/train.py. No
parameter is frozen (train.py optimises every parameter with requires_grad, and none is switched off).
Training time per run: run log (log.txt) from "training ..." to "train: ..." (wall time, includes the two per-epoch
val AUROC passes), the optimizer-loop seconds of the last train_log.jsonl step, and the whole session
(finished.json, last session only: train, scoring of every set, metrics). GPU and Slurm job from config.json.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/analysis/model_details.py
Writes results/analysis/model_details.json, model_details.csv and training_time.csv.
"""

import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

import common as C

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def m0_row():
    from sklearn.feature_extraction.text import TfidfVectorizer

    from raipi.stage1 import m0 as M0
    tr = C.D.load_set("train")
    vec = TfidfVectorizer(**{k: tuple(v) if isinstance(v, list) else v for k, v in M0.SETTINGS["tfidf"].items()})
    vec.fit(tr.text)
    return {"model": "M0", "type": "TF-IDF + logistic regression (scikit-learn)",
            "features": "word 1-2-grams, min_df 2, sublinear tf, l2-normalised TF-IDF",
            "vocabulary_size": len(vec.vocabulary_), "regulariser": "L2, C = 1.0",
            "solver": "lbfgs, max_iter 1000", "length_limit": "none (whole text)", "train_rows": len(tr),
            "loss": "logistic loss (L2-regularised)", "seeds": "1 run (deterministic)"}


def transformer_row(model, runs):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from raipi.stage1.model import SPECS
    spec = SPECS[model]
    cfg = AutoConfig.from_pretrained(spec.hf_name, revision=spec.revision, num_labels=1)
    with torch.device("meta"):
        net = AutoModelForSequenceClassification.from_config(cfg)
    n_params = sum(p.numel() for p in net.parameters())
    tc_by_seed = [json.loads((r["path"] / "config.json").read_text())["train_config"] for r in runs[model]]
    same = {k: tc_by_seed[0][k] for k in tc_by_seed[0] if all(t[k] == tc_by_seed[0][k] for t in tc_by_seed)
            and k not in ("seed", "max_hours")}
    if spec.mode == "cut":
        length = f"first {spec.length} text tokens (+2 special = 512); longer rows cut"
    else:
        length = (f"windows of {spec.length} text tokens (+2 special = {spec.length + 2}), stride {spec.stride} "
                  f"(overlap {spec.length - spec.stride}); row score = max over windows"
                  + (f"; at most {spec.train_window_cap} windows per row in training" if spec.train_window_cap else ""))
    n_layers = getattr(cfg, "num_hidden_layers", None)
    return {"model": model, "checkpoint": spec.hf_name, "revision": spec.revision, "layers": n_layers,
            "hidden_size": cfg.hidden_size, "attention_heads": cfg.num_attention_heads,
            "intermediate_size": cfg.intermediate_size, "vocab_size_tokenizer": cfg.vocab_size,
            "parameters": int(n_params), "length_setup": length,
            "optimizer": "AdamW (betas 0.9/0.999, eps 1e-8), weight decay "
                         f"{same['weight_decay']} except biases and normalisation weights",
            "learning_rate": same["lr"],
            "schedule": f"linear warmup over the first {same['warmup_frac']:.0%} of optimizer steps, then linear decay to 0",
            "gradient_clipping": same["clip"], "batch_size_rows": same["batch_rows"],
            "micro_batch_token_budget": same["token_budget"], "epochs": same["epochs"],
            "loss": "binary cross-entropy with logits on a single-logit head; multi-window rows: mean over labelled "
                    "windows; P1 bags (no span, several windows): BCE of the max window logit" if spec.mode == "windows"
                    else "binary cross-entropy with logits on a single-logit head (first window only)",
            "precision": same["precision"], "frozen_layers": "none", "checkpoint_selection": "last step (no selection)",
            "seeds": ", ".join(str(r["seed"]) for r in runs[model])}


def train_seconds(lines):
    """Sum over sessions of "training ..." to "train: ..." (or to the session's last line if it stopped early)."""
    total, start, end, done = 0.0, None, None, True
    for ts, msg in lines:
        t = datetime.fromisoformat(ts)
        if msg.startswith("training"):
            if not done:
                total += (end - start).total_seconds()
            start, end, done = t, t, False
        elif not done:
            end = t
            if msg.startswith("train:"):
                total += (end - start).total_seconds()
                done = True
    if not done:
        total += (end - start).total_seconds()
    return total


TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$")


def times(runs):
    rows = []
    for model, rs in runs.items():
        for r in rs:
            cfg = json.loads((r["path"] / "config.json").read_text())
            fin = json.loads((r["path"] / "finished.json").read_text())
            lines = [TS.match(x).groups() for x in (r["path"] / "log.txt").read_text().splitlines() if TS.match(x)]
            train_s = train_seconds(lines) if model != "M0" else None
            loop = None
            tl = r["path"] / "train_log.jsonl"
            if tl.exists():  # "seconds" restarts at 0 in a resumed session: sum the maximum of each segment
                sec = [json.loads(x).get("seconds") for x in tl.read_text().splitlines()]
                sec = [x for x in sec if x is not None]
                loop = sum(a for a, b in zip(sec, sec[1:] + [-1.0]) if b < a)
            hw = cfg["sessions"][-1]["hardware"]
            rows.append({"model": model, "seed": r["seed"],
                         "train_wall_minutes": train_s / 60 if train_s is not None else None,
                         "optimizer_loop_minutes": loop / 60 if loop else None,
                         "session_minutes": fin["session_seconds"] / 60, "sessions": len(cfg["sessions"]),
                         "gpu": "CPU (scikit-learn)" if model == "M0" else hw.get("gpu_name"), "slurm_jobs": ",".join(
                             sorted({s["hardware"]["slurm_job_id"] or "" for s in cfg["sessions"]}))})
    return rows


def main():
    runs = C.load_runs()
    rows = [m0_row()] + [transformer_row(m, runs) for m in ("M1", "M2", "M3")]
    tm = times(runs)
    df = pd.DataFrame(tm)
    agg = df.groupby("model")[["train_wall_minutes", "optimizer_loop_minutes", "session_minutes"]].agg(
        ["mean", "min", "max"])
    for r in rows:
        a = agg.loc[r["model"]]
        r["train_minutes_mean_min_max"] = [a[("train_wall_minutes", k)] for k in ("mean", "min", "max")]
        r["session_minutes_mean_min_max"] = [a[("session_minutes", k)] for k in ("mean", "min", "max")]
    C.write_csv(pd.DataFrame(rows), C.OUT / "model_details.csv")
    C.write_csv(df, C.OUT / "training_time.csv")
    C.write_json(C.clean({"models": rows, "training_time": tm}), C.OUT / "model_details.json")
    print(pd.DataFrame(rows).T.to_string())
    print(df.round(1).to_string())


if __name__ == "__main__":
    main()
