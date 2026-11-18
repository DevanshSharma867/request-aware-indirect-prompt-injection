"""
runlog.py
=========
Run records. A run directory holds:

  config.json    arguments, model spec, precision, git commit (and whether the tree was dirty), hardware, library
                 versions, SHA-256 of every data file used
  log.txt        human-readable log (appended across resumed sessions)
  train_log.jsonl  per-step loss and per-epoch validation AUROC (M1-M3)
  scores/<set>.parquet  per-row scores
  metrics.json   evaluate.evaluate_run output
  finished.json  written last
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from raipi.stage1.data import ROOT, set_path, sha256


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def library_versions() -> dict:
    import importlib

    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "tokenizers", "pyarrow"):
        try:
            out[m] = importlib.import_module(m).__version__
        except ImportError:
            out[m] = None
    return out


def data_hashes(sets) -> dict:
    return {s: sha256(set_path(s)) for s in sets}


def check_against_manifests(hashes: dict) -> list:
    """Names of data files whose hash differs from docs/v4_manifest.json or docs/data_manifest.json."""
    v4 = json.loads((ROOT / "docs" / "v4_manifest.json").read_text())["files"]
    dm = json.loads((ROOT / "docs" / "data_manifest.json").read_text())
    known = {f["path"]: f["sha256"] for f in dm["files"]}
    bad = []
    for s, h in hashes.items():
        want = v4[s]["sha256"] if s in v4 else known.get(str(set_path(s).relative_to(ROOT)))
        if want is None or want != h:
            bad.append(s)
    return bad


class Run:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        (self.dir / "scores").mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.dir / "log.txt", "a") as f:
            f.write(line + "\n")

    def write_config(self, cfg: dict) -> None:
        p = self.dir / "config.json"
        sessions = json.loads(p.read_text()).get("sessions", []) if p.exists() else []
        sessions.append({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_state(),
                         "hardware": cfg.get("hardware")})
        p.write_text(json.dumps({**cfg, "git": git_state(), "library_versions": library_versions(),
                                 "sessions": sessions}, indent=1, default=str) + "\n")

    def write_json(self, name: str, obj) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=1, default=str) + "\n")
