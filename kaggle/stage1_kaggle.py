"""
stage1_kaggle.py
================
Kaggle fallback for every stage-1 training and scoring job (decisions o): same code (a git bundle of a pinned
commit), same data (hash-checked against the committed manifests), resumable across sessions.

Attach as Kaggle datasets (inputs, read-only):
  raipi-code    raipi.bundle (git bundle create raipi.bundle HEAD) and COMMIT (one line, the commit hash)
  raipi-data    data/v4/split_seed_0/*.parquet and data/transfer/sets_adliu/* (same relative paths)
  raipi-hf      a Hugging Face cache (hub/) holding deberta-v3-base 8ccc9b6 and ModernBERT-base 8949b90
  raipi-resume  (optional) the /kaggle/working output of the previous session of the same run

Run in a notebook cell, one run per session, one GPU (T4 16 GB):
  !python /kaggle/input/raipi-code/stage1_kaggle.py --model M2 --seed 0 --precision fp32
Precision: fp32 for M1 and M2. M3: fp32 unless results/timing on a T4 recorded "oom" for fp32 at 8,192 tokens; then
fp16 (autocast with gradient scaling). The run's config.json records precision and hardware.
The session stops training cleanly at --max-hours (default 11; Kaggle sessions end at 12 h) with its state saved;
save the notebook version, attach its output as raipi-resume and run the same cell again.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

IN = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def sh(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=kw.pop("check", True), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["M0", "M1", "M2", "M3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--stages", default="train,score,eval")
    a = ap.parse_args()
    code, data, hf, resume = IN / "raipi-code", IN / "raipi-data", IN / "raipi-hf", IN / "raipi-resume"
    commit = (code / "COMMIT").read_text().strip()
    repo = WORK / "raipi"
    if not repo.exists():
        sh("git", "clone", "-q", code / "raipi.bundle", repo)
    sh("git", "-C", repo, "checkout", "-q", "-f", commit)
    for sub in ("data/v4/split_seed_0", "data/transfer/sets_adliu"):
        (repo / sub).parent.mkdir(parents=True, exist_ok=True)
        if not (repo / sub).exists():
            os.symlink(data / sub, repo / sub)
    name = f"{a.model}_seed{a.seed}"
    out_results, out_ckpt = WORK / "results" / "stage1", WORK / "ckpt"
    if resume.exists() and not (out_results / name).exists():  # previous session's output -> writable copy
        for src, dst in ((resume / "results" / "stage1" / name, out_results / name), (resume / "ckpt" / name,
                                                                                         out_ckpt / name)):
            if src.exists():
                shutil.copytree(src, dst)
    env = {**os.environ, "HF_HOME": str(hf), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"}
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", repo / "requirements.txt")
    sh(sys.executable, repo / "scripts" / "check_data_hashes.py", env=env)
    r = sh(sys.executable, repo / "scripts" / "stage1_run.py", "--model", a.model, "--seed", a.seed, "--precision",
           a.precision, "--max-hours", a.max_hours, "--stages", a.stages, "--run-root", out_results, "--ckpt-root",
           out_ckpt, env=env, check=False)
    if r.returncode == 3:
        print("training paused with its state saved: attach this output as raipi-resume and run again")
    elif r.returncode:
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
