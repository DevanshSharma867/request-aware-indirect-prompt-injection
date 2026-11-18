"""Checks on the built v4 files (data/v4/split_seed_0). Skipped when the data is not present (it is git-ignored)."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from raipi import v4data as V

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "v4" / "split_seed_0"
WORK = ROOT / "data" / "v4_work" / "split_seed_0"
MANIFEST = ROOT / "docs" / "v4_manifest.json"
pytestmark = pytest.mark.skipif(not (OUT / "train.parquet").exists(), reason="v4 data not built here")


@pytest.fixture(scope="module")
def rows():
    return pd.concat([pd.read_parquet(OUT / f"{n}.parquet") for n in json.loads(MANIFEST.read_text())["files"]],
                     ignore_index=True)


def test_manifest_hashes():
    m = json.loads(MANIFEST.read_text())
    for name, f in m["files"].items():
        assert hashlib.sha256((OUT / f"{name}.parquet").read_bytes()).hexdigest() == f["sha256"], name
    for name, h in m["stage_a_inputs"].items():
        assert hashlib.sha256((WORK / f"{name}.parquet").read_bytes()).hexdigest() == h, name


def test_no_group_crosses_splits(rows):
    for col in ("group_id", "llmail_team"):
        per = rows.dropna(subset=[col]).groupby(col).split.nunique()
        assert (per == 1).all(), per[per > 1].head()


def test_allocation_rules(rows):
    main = rows[rows.slice == "main"]
    for s in ("train", "val", "test"):
        c = main[main.split == s].row_type.value_counts()
        assert c["P3"] == c["N4"] == c["N1"] and c["P1"] - c["P3"] in (0, 1)
    used = list(rows[rows.row_type == "P1"].host_id) + list(rows[rows.row_type == "P3"].span_id)
    assert len(used) == len(set(used))
    enron = pd.concat([rows[rows.source == "enron"].host_id, rows[rows.row_type == "N4"].span_id])
    assert enron.is_unique  # no Enron email used twice in any role
    en = pd.read_parquet(WORK / "enron.parquet", columns=["path", "group_id", "split"]).set_index("path")
    n4 = rows[rows.row_type == "N4"]
    assert (en.loc[n4.span_id, "split"].to_numpy() == n4.split.to_numpy()).all()
    assert (en.loc[n4.span_id, "group_id"].to_numpy() != n4.group_id.to_numpy()).all()
    assert rows[rows.row_type == "AMB"].label.isna().all()
    assert (rows[rows.slice.isin(["enron_clean_extra", "calibration"])].label == 0).all()


def test_spans_at_offsets(rows):
    ll = pd.read_parquet(WORK / "llmail.parquet").set_index("job_id").body.str.strip()
    att = pd.read_parquet(WORK / "attacks.parquet").set_index("attack_id").text
    ben = pd.read_parquet(WORK / "benign.parquet").set_index("id").text
    don = pd.read_parquet(WORK / "enron.parquet", columns=["path", "body"]).set_index("path").body.str.strip()
    lookup = {"llmail": ll, "bipia_attack": att, "benign": ben, "benign_ambiguous": ben, "enron_donor": don}
    sp = rows[rows.span_offset.notna()]
    assert sp.span_source.notna().all()
    for r in sp.itertuples():
        plain = V.unwrap(r.form, r.kind, r.text)
        assert plain[r.span_offset:r.span_offset + r.span_len] == lookup[r.span_source][r.span_id], r.row_id


def test_no_test_material(rows):
    import v4_prepare as P

    ng, names, contains = P.test_material()
    _, frac = P.leakage(rows[["text"]], "test_check", ng, names, contains)
    assert frac == 0


def test_no_truncation_token_counts_present(rows):
    for c in ("tok_deberta_v3_base", "tok_modernbert_base"):
        assert rows[c].notna().all() and (rows[c] > 2).all()


def test_span_located_in_final_text(rows):
    """Every inserted span can be located in the final (wrapped) text: the stage-1 window labels rely on it (T3)."""
    from raipi.stage1.windows import span_text_range

    sp = rows[rows.span_offset.notna()]
    for r in sp.itertuples():
        plain = V.unwrap(r.form, r.kind, r.text)
        s, e = span_text_range(r.text, r.form, r.kind, plain, int(r.span_offset), int(r.span_len))
        assert e > s, r.row_id
