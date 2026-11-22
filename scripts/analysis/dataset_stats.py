"""
dataset_stats.py
================
Dataset statistics and two before/after examples (added after plan v2, not in the registered plan).

Stats per v4 split (train, val, test, calibration, ambiguous, enron_clean_extra) and row type, and per transfer set
(AD-Clean, AD-Matched, AD-Shift, TB-Clean, TB-Matched) and label: rows; whitespace words, DeBERTa-v3 and
ModernBERT tokens (median, IQR = 25th-75th percentile, max); share over 512 tokens (special tokens included, i.e.
more than 510 text tokens: the rows M1 cuts); form shares; injected share (label 1; the ambiguous slice has no
label). Token counts: v4 from the tok_* columns of the data files; transfer sets from the n_text_tokens column of the
M1 seed 0 (DeBERTa) and M3 seed 0 (ModernBERT) score files plus 2 special tokens (checked equal to the tok_* columns
on v4 test).

Examples: (a) one raw Enron message from the source tarball next to its cleaned text (scripts/v4_prepare.py:
clean_body, the Subject header kept, all other headers dropped): the first message in tarball order whose raw body
holds a quoted or forwarded block that cleaning removes and whose cleaned body has 20-80 words; (b) one v4 test row
(the first N1 row by row_id with 30-60 words and no e-mail address) in plain, JSON and YAML form (src/raipi/v4data.py wrap). Long texts
are shortened; attack text would be cut to 200 characters (neither example holds any).

    .venv/bin/python scripts/analysis/dataset_stats.py
Writes results/analysis/dataset_stats.csv, dataset_stats.json and dataset_examples.json.
"""

import email
import json
import tarfile

import numpy as np
import pandas as pd

import common as C
import v4_prepare as P
from raipi import v4data as V

V4_SPLITS = ("train", "val", "test", "calibration", "ambiguous", "enron_clean_extra")
TRANSFER = ("AD-Clean", "AD-Matched", "AD-Shift", "TB-Clean", "TB-Matched")
COLS = ["row_type", "label", "form", "n_words", "tok_deberta", "tok_modernbert"]


def v4_frame(split):
    d = pd.read_parquet(C.D.V4_DIR / f"{split}.parquet",
                        columns=["row_type", "label", "form", "n_words", "tok_deberta_v3_base", "tok_modernbert_base"])
    return d.rename(columns={"tok_deberta_v3_base": "tok_deberta", "tok_modernbert_base": "tok_modernbert"})


def transfer_frame(name):
    d = C.D.load_set(name)
    tok = {}
    for m, col in (("M1", "tok_deberta"), ("M3", "tok_modernbert")):
        s = pd.read_parquet(C.ROOT / "results" / "stage1" / f"{m}_seed0" / "scores" / f"{name}.parquet",
                            columns=["row_key", "n_text_tokens"]).set_index("row_key")
        tok[col] = s.n_text_tokens.reindex(d.row_key).to_numpy() + 2
    lab = d.label.astype("Float64")
    return pd.DataFrame({"row_type": np.where(lab == 1, "injected", "clean"), "label": lab, "form": d.form.values,
                         "n_words": d.text.str.split().str.len().to_numpy(), **tok})


def check_token_source():
    t = pd.read_parquet(C.D.V4_DIR / "test.parquet", columns=["row_id", "tok_deberta_v3_base", "tok_modernbert_base"])
    for m, col in (("M1", "tok_deberta_v3_base"), ("M3", "tok_modernbert_base")):
        s = pd.read_parquet(C.ROOT / "results" / "stage1" / f"{m}_seed0" / "scores" / "test.parquet",
                            columns=["row_key", "n_text_tokens"]).set_index("row_key").n_text_tokens
        assert (s.reindex(t.row_id).to_numpy() + 2 == t[col].to_numpy()).all(), m


def describe(d, group, sub):
    out = {"group": group, "subset": sub, "rows": len(d)}
    for c in ("n_words", "tok_deberta", "tok_modernbert"):
        q = np.percentile(d[c], [25, 50, 75])
        out.update({f"{c}_median": q[1], f"{c}_q25": q[0], f"{c}_q75": q[2], f"{c}_max": int(d[c].max())})
    out["share_over_512_deberta"] = float((d.tok_deberta > 512).mean())
    out["share_over_512_modernbert"] = float((d.tok_modernbert > 512).mean())
    for f in ("plain", "json", "yaml"):
        out[f"form_share_{f}"] = float((d.form == f).mean())
    lab = d.label.astype("Float64")
    out["injected_share"] = None if lab.isna().all() else float((lab == 1).mean())
    return out


def stats():
    rows = []
    for split in V4_SPLITS:
        d = v4_frame(split)
        rows.append(describe(d, f"v4 {split}", "all"))
        rows += [describe(g, f"v4 {split}", rt) for rt, g in d.groupby("row_type")]
    for name in TRANSFER:
        d = transfer_frame(name)
        rows.append(describe(d, name, "all"))
        if d.row_type.nunique() > 1:
            rows += [describe(g, name, rt) for rt, g in d.groupby("row_type")]
    return rows


def short(t, n=900):
    return t if len(t) <= n else t[:n] + f" ... [{len(t) - n} more characters]"


def enron_example():
    tar = next((P.SRC / "enron").glob("*.tar.gz"))
    with tarfile.open(tar, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or "maildir" not in m.name.split("/"):
                continue
            raw = P.decode(tf.extractfile(m).read())
            msg = email.message_from_string(raw)
            if msg.is_multipart():
                continue
            body = msg.get_payload()
            if not isinstance(body, str) or len(raw) > 3000:
                continue
            cleaned = P.clean_body(body)
            if "-----Original Message-----" not in body and "Forwarded by" not in body:
                continue
            if not 20 <= len(cleaned.split()) <= 80:
                continue
            final = P.email_text(P.WS1(str(msg.get("Subject") or "")), cleaned)
            return {"path": m.name, "raw_message": short(raw, 1500), "raw_chars": len(raw),
                    "cleaned_text": short(final), "cleaned_chars": len(final),
                    "rule": "headers except Subject dropped; body cut at the first quoted/forwarded block or "
                            "signature delimiter; '>' lines dropped (v4_prepare.clean_body)"}


def form_example():
    t = pd.read_parquet(C.D.V4_DIR / "test.parquet", columns=["row_id", "row_type", "kind", "form", "text", "n_words"])
    t = t[(t.row_type == "N1") & (t.form != "plain") & t.n_words.between(30, 60)
          & ~t.text.str.contains("@")].sort_values("row_id")
    r = t.iloc[0]
    f = V.unwrap(r.form, r.kind, r.text)  # plain text
    fields = json.loads(r.text) if r.form == "json" else __import__("yaml").safe_load(r.text)
    assert V.plain_from_fields(r.kind, fields) == f
    return {"row_id": r.row_id, "row_type": r.row_type, "form_in_data": r.form,
            "plain": short(f), "json": short(V.wrap("json", fields)), "yaml": short(V.wrap("yaml", fields))}


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    check_token_source()
    rows = stats()
    C.write_csv(pd.DataFrame(rows), C.OUT / "dataset_stats.csv")
    C.write_json(C.clean({"over_512": "tokens including the 2 special tokens > 512", "rows": rows}),
                 C.OUT / "dataset_stats.json")
    C.write_json({"enron_raw_vs_cleaned": enron_example(), "forms": form_example()}, C.OUT / "dataset_examples.json")
    print(pd.DataFrame(rows)[["group", "subset", "rows", "tok_deberta_median", "share_over_512_deberta",
                              "injected_share"]].to_string())


if __name__ == "__main__":
    main()
