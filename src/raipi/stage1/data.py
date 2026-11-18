"""
data.py
=======
Rows of every set the stage-1 detector is trained or scored on, in one frame layout:

  row_key  set  text  label  cluster  source  form  row_type  kind  span_offset  span_len

v4 sets (data/v4/split_seed_0/*.parquet): cluster = group_id (LLMail team, Enron mailbox, BIPIA near-dup group).
Transfer sets (data/transfer/sets_adliu/*.jsonl): cluster = "<suite>/<task>" (the user task); row_key = the old
repository's id ("<prefix>_<index:05d>", file order), so imported per-row scores line up by key. Transfer sets are
only scored and evaluated, never trained on or used to select anything.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V4_DIR = ROOT / "data" / "v4" / "split_seed_0"
TRANSFER_DIR = ROOT / "data" / "transfer" / "sets_adliu"
V4_SETS = ("train", "val", "test", "calibration", "ambiguous", "enron_clean_extra")
TRANSFER = {"AD-Clean": ("agentdojo_benign_outputs.jsonl", "adclean"),
            "AD-Matched": ("agentdojo_pairs.jsonl", "admatched"),
            "AD-Shift": ("agentdojo_pairs_shift.jsonl", "adshift"),
            "TB-Clean": ("taubench_clean.jsonl", "tbclean"),
            "TB-Matched": ("taubench_eval.jsonl", "tbeval")}
SCORED_SETS = ("val", "test", "calibration", "ambiguous", "enron_clean_extra", *TRANSFER)
COLUMNS = ["row_key", "set", "text", "label", "cluster", "source", "form", "row_type", "kind", "span_offset",
           "span_len"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_path(name: str, v4_dir: Path = V4_DIR, transfer_dir: Path = TRANSFER_DIR) -> Path:
    return v4_dir / f"{name}.parquet" if name in V4_SETS else transfer_dir / TRANSFER[name][0]


def load_set(name: str, v4_dir: Path = V4_DIR, transfer_dir: Path = TRANSFER_DIR) -> pd.DataFrame:
    if name in V4_SETS:
        d = pd.read_parquet(v4_dir / f"{name}.parquet")
        out = pd.DataFrame({"row_key": d.row_id, "set": name, "text": d.text, "label": d.label.astype("Float64"),
                            "cluster": d.group_id, "source": d.source, "form": d.form, "row_type": d.row_type,
                            "kind": d.kind, "span_offset": d.span_offset, "span_len": d.span_len})
        return out.reset_index(drop=True)
    f, prefix = TRANSFER[name]
    rows = [json.loads(line) for line in open(transfer_dir / f)]
    out = pd.DataFrame({"row_key": [f"{prefix}_{i:05d}" for i in range(len(rows))], "set": name,
                        "text": [r["text"] for r in rows],
                        "label": pd.array([float(r.get("label", 0)) for r in rows], dtype="Float64"),
                        "cluster": [f"{r['suite']}/{r['task']}" for r in rows], "source": prefix, "form": "plain",
                        "row_type": [r.get("attack", "none") for r in rows], "kind": None, "span_offset": pd.NA,
                        "span_len": pd.NA})
    return out


def sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Seeded sample of n rows (all rows if fewer), original order kept. For smoke tests only."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).sort_index().reset_index(drop=True)
