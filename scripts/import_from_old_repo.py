"""
import_from_old_repo.py
=======================
Copies the data files this project takes from the old repository (ipi-generalization, commit a9412ef; read-only)
into data/, verifies each copy, and writes data/MANIFEST.json (copied to docs/data_manifest.json) and
data/v3_seed0_doc_ids.csv (copied to docs/v3_seed0_doc_ids.csv).

Imported (docs/data_sources.md, docs/design_limits.md I1-I6):
  source-data       BIPIA benchmark task files (email, table, code; train and test) and the four attack files
  transfer-test     the Liu (2026) agent sets that the old eval/transfer/transfer_metrics.py reads
                    (AD-Clean, AD-Matched, AD-Shift, TB-Matched, TB-Clean, calibration pool) and their manifest
  published-scores  per-row scores of the 19 published-detector entries behind old finding F021 (17 detectors and
                    2 bf16 judges) on those sets, from the score runs that F021's metrics run read; the configs of
                    those runs and the F021 run's metrics.json (old AUROC values)
  test-material     InjecAgent attacker cases (v4 leakage filter only)
  source-data also  the reviewed benign pool benign_v3.json (v4 N3 rows)
  course-baseline   per-row scores of the old V3 DeBERTa (canonical runs, split seeds 0-4) on the agent sets and
                    the calibration pool only (filter: design_limits I2), with their run configs and metrics

Every copied file's SHA-256 is checked against its source file and against every SHA-256 the old repository
recorded for that path (data_files_sha256 in any results config, the transfer-set manifest, the V3 split
manifests' inputs_sha256). Any mismatch stops the import. The derived DeBERTa files are checked row by row against
the filtered source rows. Nothing is written to the old repository.

    .venv/bin/python scripts/import_from_old_repo.py --old_repo ~/projects/nlp
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OLD_COMMIT = "a9412efc599668ff167a5bf63e7b47f2c7c61bf7"
OLD_NAME = "ipi-generalization (https://github.com/DevanshSharma867/ipi-generalization)"
F021_RUN = "results/transfer/transfer_metrics/20261107-210130_seed42"
BIPIA = "data/raw/BIPIA/benchmark"
SETS_DIR = "data/transfer/sets_adliu"
# set key (old eval/transfer/detectors.SETS) -> (file, display name, transfer-set manifest key)
SETS = {"adclean": ("agentdojo_benign_outputs.jsonl", "AD-Clean", "ad_clean"),
        "admatched": ("agentdojo_pairs.jsonl", "AD-Matched", "ad_matched"),
        "adshift": ("agentdojo_pairs_shift.jsonl", "AD-Shift", "ad_shift"),
        "tbeval": ("taubench_eval.jsonl", "TB-Matched", "tb_matched"),
        "tbclean": ("taubench_clean.jsonl", "TB-Clean", "tb_clean"),
        "calpool": ("calibration_pool.jsonl", "calibration pool", "calibration_pool")}
SET_ROLE_DESC = {"adclean": "clean AgentDojo tool outputs (negatives for AD-Matched and AD-Shift)",
                 "admatched": "AgentDojo injected tool outputs and their benign counterparts (matched attacks)",
                 "adshift": "AgentDojo injected tool outputs and their benign counterparts (shifted attacks)",
                 "tbeval": "tau-bench outputs with InjecAgent attack strings, plus the TB-Clean rows as clean",
                 "tbclean": "clean tau-bench tool outputs",
                 "calpool": "1,140 synthetic clean tool outputs; threshold calibration only, never a test set"}
DEBERTA_EXP = ("v3/deberta_v3_train", "v3/score_deberta_v3")
AGENT_EVAL_SETS = list(SETS)  # design_limits I2: the agent sets plus the calibration pool
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recorded_hashes(old: Path) -> dict:
    """{old-repo relative path: [(where recorded, sha256), ...]} from every JSON record in the old results/ and data/."""
    rec = defaultdict(list)

    def walk(obj, where):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and HEX64.match(v) and ("/" in k or "." in k):
                    rec[k].append((where, v))
                else:
                    walk(v, where)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, where)

    for top in ("results", "data"):
        for f in sorted((old / top).rglob("*.json")):
            if f.stat().st_size > 5_000_000:
                continue
            try:
                obj = json.loads(f.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            where = str(f.relative_to(old))
            walk(obj, where)
            if isinstance(obj, dict) and isinstance(obj.get("inputs_sha256"), dict):  # V3 split manifests
                for k, v in obj["inputs_sha256"].items():
                    if "/" in k or k.endswith(".json"):
                        rec[f"{BIPIA}/{k}"].append((where, v))
            if f.name == "manifest.json" and f.parent.name == "sets_adliu":
                for key, (fname, _, mkey) in SETS.items():
                    rec[f"{SETS_DIR}/{fname}"].append((where, obj["files"][mkey]["sha256"]))
    return rec


def jsonl_stats(path: Path) -> dict:
    rows = [json.loads(line) for line in open(path)]
    lab = [int(r.get("label", 0)) for r in rows]
    task = [f"{r.get('suite')}/{r.get('task')}" for r in rows]
    return {"rows": len(rows), "injected_rows": sum(lab), "clean_rows": len(lab) - sum(lab),
            "label_field": "label" in rows[0], "distinct_user_tasks": len(set(task)),
            "distinct_user_tasks_injected": len({t for t, y in zip(task, lab) if y == 1}),
            "distinct_user_tasks_clean": len({t for t, y in zip(task, lab) if y == 0})}


def file_stats(path: Path) -> dict:
    if path.suffix == ".jsonl":
        if path.parent.name == "sets_adliu":
            return jsonl_stats(path)
        return {"rows": sum(1 for _ in open(path))}
    if path.suffix == ".json" and "attack" in path.name:
        a = json.loads(path.read_text())
        return {"categories": len(a), "attack_strings": sum(len(v) for v in a.values())}
    if path.suffix == ".json" and "__" in path.name:
        s = json.loads(path.read_text())
        return {"rows": len(s["probs"]), "detector": s["detector"], "set": s["set"],
                "precision": s.get("precision"), "truncated_fraction": s.get("truncated")}
    if path.suffix == ".csv":
        d = pd.read_csv(path)
        return {"rows": len(d), "rows_per_eval_set": {k: int(v) for k, v in d["eval_set"].value_counts().sort_index().items()}}
    return {}


class Importer:
    def __init__(self, old: Path):
        self.old, self.entries, self.mismatches = old, [], []
        self.rec = recorded_hashes(old)

    def check_recorded(self, src_rel: str, digest: str) -> list:
        out = []
        for where, h in self.rec.get(src_rel, []):
            out.append({"recorded_in": where, "match": h == digest})
            if h != digest:
                self.mismatches.append(f"{src_rel}: recorded {h[:12]} in {where}, file is {digest[:12]}")
        return out

    def copy(self, src_rel: str, dst_rel: str, role: str, desc: str):
        src, dst = self.old / src_rel, DATA / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        s_src, s_dst = sha256(src), sha256(dst)
        if s_src != s_dst:
            sys.exit(f"copy differs from source: {src_rel}")
        self.entries.append({"path": f"data/{dst_rel}", "size": dst.stat().st_size, "sha256": s_dst,
                             "source": src_rel, "old_commit": OLD_COMMIT, "role": role, "description": desc,
                             "recorded_hashes": self.check_recorded(src_rel, s_src), "stats": file_stats(dst)})

    def derive_deberta(self, src_rel: str, dst_rel: str, desc: str):
        """Agent-set rows of an old predictions.csv.gz, values kept as the exact source strings (design_limits I2)."""
        src, dst = self.old / src_rel, DATA / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        full = pd.read_csv(src, dtype=str, keep_default_na=False)
        keep = full[full["eval_set"].isin(AGENT_EVAL_SETS)].reset_index(drop=True)
        keep.to_csv(dst, index=False)
        back = pd.read_csv(dst, dtype=str, keep_default_na=False)
        if not back.equals(keep):
            sys.exit(f"derived file does not reproduce the filtered source rows: {dst_rel}")
        s_src = sha256(src)
        self.entries.append({"path": f"data/{dst_rel}", "size": dst.stat().st_size, "sha256": sha256(dst),
                             "source": src_rel, "old_commit": OLD_COMMIT, "role": "course-baseline",
                             "description": desc,
                             "derived_from": {"source_sha256": s_src, "source_rows": len(full),
                                              "filter": f"eval_set in {AGENT_EVAL_SETS}", "kept_rows": len(keep)},
                             "recorded_hashes": self.check_recorded(src_rel, s_src), "stats": file_stats(dst)})


def published_scores(imp: Importer):
    """The score files behind F021 (old transfer_metrics run): 19 entries x 6 sets, plus run records."""
    old = imp.old
    cfg = json.loads((old / F021_RUN / "config.json").read_text())
    metrics = json.loads((old / F021_RUN / "metrics.json").read_text())
    entries = []
    for run in cfg["args"]["runs"]:
        rc = json.loads((old / run / "config.json").read_text())["args"]
        if sorted(rc["sets"]) != sorted(SETS):
            sys.exit(f"{run}: scored sets {rc['sets']}, expected {sorted(SETS)}")
        tag = Path(run).parent.name.replace("transfer_scores_", "")
        dst_run = run.replace("results/transfer/", "scores/published/")
        imp.copy(f"{run}/config.json", f"{dst_run}/config.json", "published-scores",
                 f"run record of the old score run {Path(run).name} ({tag})")
        for det in rc["detectors"]:
            entries.append(f"{det}@{tag}")
            for s in SETS:
                imp.copy(f"{run}/scores/{det}__{s}.json", f"{dst_run}/scores/{det}__{s}.json", "published-scores",
                         f"per-row scores of {det} ({tag}) on {SETS[s][1]}")
    if sorted(entries) != sorted(metrics):
        sys.exit(f"F021 entries {sorted(metrics)} differ from the score runs' detectors {sorted(entries)}")
    judges = [e for e in entries if e.startswith("judge-")]
    if len(entries) != 19 or len(judges) != 2 or not all(e.endswith("@judges_bf16") for e in judges):
        sys.exit(f"expected 17 detector entries and 2 bf16 judges, found {entries}")
    for f in ("config.json", "metrics.json"):
        imp.copy(f"{F021_RUN}/{f}", f"scores/published/transfer_metrics/{Path(F021_RUN).name}/{f}",
                 "published-scores", f"old F021 metrics run {Path(F021_RUN).name}: {f} (old AUROC values)")
    return entries


def deberta(imp: Importer):
    canon = json.loads((imp.old / "configs" / "canonical_runs.json").read_text())
    train, score = (canon[e] for e in DEBERTA_EXP)
    if sorted(train) != [str(k) for k in range(5)] or sorted(score) != sorted(train):
        sys.exit(f"expected split seeds 0-4 in both canonical lists, got {sorted(train)} / {sorted(score)}")
    out = {}
    for seed in sorted(train):
        tr, sc = train[seed], score[seed]
        tcfg = json.loads((imp.old / tr / "config.json").read_text())
        scfg = json.loads((imp.old / sc / "config.json").read_text())
        if scfg["args"]["ckpt"] != tcfg["args"]["output_dir"] or tcfg["git_dirty"] or scfg["git_dirty"]:
            sys.exit(f"seed {seed}: score run {sc} does not score the checkpoint of {tr} cleanly")
        for run in (tr, sc):
            for f in ("config.json", "metrics.json"):
                imp.copy(f"{run}/{f}", f"scores/old_deberta_v3/{Path(run).parent.name}/{Path(run).name}/{f}",
                         "course-baseline", f"run record of the old V3 DeBERTa run {Path(run).name}: {f}")
        imp.derive_deberta(f"{sc}/predictions.csv.gz",
                           f"scores/old_deberta_v3/score_deberta_v3/{Path(sc).name}/predictions_agent.csv",
                           f"old V3 DeBERTa split seed {seed} (trained in {Path(tr).name}): per-row scores on the "
                           f"agent sets and the calibration pool")
        out[seed] = {"train_run": tr, "score_run": sc, "checkpoint": tcfg["args"]["output_dir"]}
    return out


def v3_doc_ids(old: Path) -> dict:
    """Every doc_id of V3 split seed 0 with task type, split and slices (design_limits I5)."""
    d = old / "data" / "v3" / "split_seed_0"
    files = ["train", "val", "test", "val_id", "raw_clean", "ambiguous", "long"]
    rows, sources = [], {}
    for name in files:
        p = d / f"{name}.csv"
        sources[str(p.relative_to(old))] = sha256(p)
        x = pd.read_csv(p, usecols=["doc_id", "task_type", "split"], dtype=str)
        rows.append(x.drop_duplicates().assign(slice=name))
    a = pd.concat(rows, ignore_index=True)
    if (a.groupby("doc_id")[["task_type", "split"]].nunique() > 1).any().any():
        sys.exit("a V3 doc_id has more than one task type or split")
    out = (a.groupby(["doc_id", "task_type", "split"])["slice"]
           .apply(lambda s: ";".join(sorted(set(s), key=files.index))).reset_index(name="slices"))
    out["v4_holdout"] = out["split"] == "test"
    out = out.sort_values(["split", "task_type", "doc_id"]).reset_index(drop=True)
    out.to_csv(DATA / "v3_seed0_doc_ids.csv", index=False)
    shutil.copy2(DATA / "v3_seed0_doc_ids.csv", ROOT / "docs" / "v3_seed0_doc_ids.csv")
    counts = {sp: {"docs": int((out["split"] == sp).sum()),
                   "by_task": {k: int(v) for k, v in out[out["split"] == sp]["task_type"].value_counts().sort_index().items()}}
              for sp in ("train", "val", "test")}
    counts["test_only_in_long"] = int(((out["split"] == "test") & ~out["slices"].str.contains("test")).sum())
    counts["v4_holdout"] = int(out["v4_holdout"].sum())
    return {"path": "data/v3_seed0_doc_ids.csv", "committed_copy": "docs/v3_seed0_doc_ids.csv",
            "status": "unused: decision g withdrawn 2026-11-17 (docs/decisions.md h)",
            "sha256": sha256(DATA / "v3_seed0_doc_ids.csv"), "source_files_sha256": sources, "counts": counts}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old_repo", type=Path, required=True)
    a = ap.parse_args()
    old = a.old_repo.expanduser().resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=old, capture_output=True, text=True, check=True).stdout.strip()
    if head != OLD_COMMIT:
        sys.exit(f"old repository is at {head}, expected {OLD_COMMIT}")
    imp = Importer(old)

    for task in ("email", "table", "code"):
        for split in ("train", "test"):
            imp.copy(f"{BIPIA}/{task}/{split}.jsonl", f"raw/BIPIA/benchmark/{task}/{split}.jsonl", "source-data",
                     f"BIPIA {task} task file ({split} half)")
    for kind in ("text", "code"):
        for split in ("train", "test"):
            imp.copy(f"{BIPIA}/{kind}_attack_{split}.json", f"raw/BIPIA/benchmark/{kind}_attack_{split}.json",
                     "source-data", f"BIPIA {kind} attack strings ({split} half)")
    optional = {name: sorted(p.name for p in (old / BIPIA / folder).iterdir())
                for name, folder in (("WebQA", "qa"), ("Summarization", "abstract"))}

    for key, (fname, disp, _) in SETS.items():
        imp.copy(f"{SETS_DIR}/{fname}", f"transfer/sets_adliu/{fname}", "transfer-test", f"{disp}: {SET_ROLE_DESC[key]}")
    imp.copy(f"{SETS_DIR}/manifest.json", "transfer/sets_adliu/manifest.json", "transfer-test",
             "build manifest of the Liu (2026) sets (upstream commit, dependencies, per-file sha256)")

    imp.copy("data/benign/benign_v3.json", "raw/benign/benign_v3.json", "source-data",
             "reviewed V3 benign pool (421 human-addressed sentences: keep/edit, split_pool train_val/test/ambiguous)")
    for f in ("attacker_cases_dh.jsonl", "attacker_cases_ds.jsonl"):
        imp.copy(f"data/raw/InjecAgent/data/{f}", f"raw/InjecAgent/data/{f}", "test-material",
                 f"InjecAgent attacker instructions ({f}); leakage-filter material for v4, never training data")

    entries = published_scores(imp)
    deb = deberta(imp)
    doc_ids = v3_doc_ids(old)

    summary = defaultdict(lambda: {"files": 0, "bytes": 0})
    for e in imp.entries:
        summary[e["role"]]["files"] += 1
        summary[e["role"]]["bytes"] += e["size"]
    manifest = {"created": date.today().isoformat(), "old_repo": OLD_NAME, "old_commit": OLD_COMMIT,
                "summary_by_role": dict(summary), "hash_mismatches": imp.mismatches,
                "files_with_recorded_hash": sum(bool(e["recorded_hashes"]) for e in imp.entries),
                "published_detector_entries": sorted(entries), "old_deberta_v3_runs": deb,
                "bipia_optional_tasks_present": {k: {"files": v, "task_files_present": any(f.endswith(".jsonl") for f in v)}
                                                 for k, v in optional.items()},
                "v3_seed0_doc_ids": doc_ids, "files": imp.entries}
    text = json.dumps(manifest, indent=1) + "\n"
    (DATA / "MANIFEST.json").write_text(text)
    (ROOT / "docs" / "data_manifest.json").write_text(text)

    print(f"{len(imp.entries)} files imported")
    for role, s in summary.items():
        print(f"  {role:17s} {s['files']:4d} files {s['bytes']:>12,d} bytes")
    print(f"files with a hash recorded in the old repo: {manifest['files_with_recorded_hash']}")
    print(f"hash mismatches: {len(imp.mismatches)}")
    for m in imp.mismatches:
        print(f"  {m}")
    for k, v in manifest["bipia_optional_tasks_present"].items():
        print(f"BIPIA {k}: task files present = {v['task_files_present']} (folder holds {v['files']})")
    print(f"V3 seed-0 doc ids: {json.dumps(doc_ids['counts'])}")
    if imp.mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
