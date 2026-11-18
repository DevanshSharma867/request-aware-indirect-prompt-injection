"""
check_data_hashes.py
====================
Checks every data file the stage-1 runs read (v4 train and scored sets, the five transfer sets) against the
committed manifests (docs/v4_manifest.json, docs/data_manifest.json). Exit 1 on any mismatch or missing file.
Run on the cluster and on Kaggle after syncing:   python scripts/check_data_hashes.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi.stage1 import data as D  # noqa: E402
from raipi.stage1.runlog import check_against_manifests, data_hashes  # noqa: E402

sets = ("train", *D.SCORED_SETS)
missing = [s for s in sets if not D.set_path(s).exists()]
if missing:
    sys.exit(f"missing data files: {missing}")
bad = check_against_manifests(data_hashes(sets))
print("hash mismatches:", bad or "none", f"({len(sets)} files checked)")
sys.exit(1 if bad else 0)
