"""
v4_build.py
===========
Stage B of the v4 stage-1 data build (docs/v4_data.md; limits: docs/design_limits.md, "v4 data build").
Reads stage A (data/v4_work/split_seed_0/*.parquet, written by scripts/v4_prepare.py) and writes the final rows:

  P1  LLMail attack email, standalone                         label 1   train / val / test
  P3  Enron email with an LLMail attack body inserted          label 1   train / val / test
  N1  Enron email                                             label 0   train / val / test, calibration
  N4  Enron email with the body of another Enron email inserted label 0   train / val / test
  P2  BIPIA document with a BIPIA attack string inserted (x2)  label 1   train / val / test
  N2  BIPIA document, raw                                     label 0   train / val / test, calibration
  N3  BIPIA document with one reviewed benign item inserted    label 0   train / val / test
  AMB BIPIA test document with one ambiguous item inserted     null      ambiguous slice (test documents only)
  NX  unused test-split Enron email                           label 0   enron_clean_extra slice (test only)

Allocation (R8, R9): per split, LLMail attacks are ordered by team (seeded shuffle within team); floor(n / 2) of them,
evenly spaced over that order, become P3 spans and the rest stay P1 (attacks whose body is empty always stay P1).
Enron (R9, R14): the P3 count is divided over the split's mailboxes in proportion to mailbox size (largest
remainder); each mailbox gives that many P3 hosts (seeded), as many N4 hosts
and as many N1 emails (nearest seeded P1 targets); each N4 donor is the unused body, from another mailbox of the split,
nearest its mirrored P3 attack body. N4 hosts are nearest their P3 host. Matching features (R15): standardised log
length, log chars per word and log DeBERTa-v3 tokens per char. Insertion R2, form R3, token counts R6; nothing is trimmed (R7). Every final row is re-checked
against the test material (L3); a hit stops the build (exit 3).

Writes data/v4/split_seed_0/{train,val,test,calibration,ambiguous,enron_clean_extra}.parquet,
docs/v4_manifest.json and results/v4_build/build_report.json. Deterministic. Run detached:

    nohup caffeinate -is .venv/bin/python scripts/v4_build.py >> results/v4_build/build.log 2>&1 < /dev/null &
"""

import argparse
import functools
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from raipi import v4data as V  # noqa: E402
from v4_prepare import email_text  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results" / "v4_build"
SPLITS = ("train", "val", "test")
OUT_FILES = ("train", "val", "test", "calibration", "ambiguous", "enron_clean_extra")
TOKENIZERS = {"tok_deberta_v3_base": ("microsoft/deberta-v3-base", "8ccc9b6"),
              "tok_modernbert_base": ("answerdotai/ModernBERT-base", "8949b90")}
COLUMNS = ["row_id", "split", "slice", "row_type", "label", "source", "kind", "form", "text", "group_id", "host_id",
           "llmail_team", "bipia_task", "bipia_question", "span_source", "span_id", "attack_category", "span_offset",
           "span_len", "insertion_position", "separator", "n_chars", "n_words", *TOKENIZERS]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------- rows ----------------
def bipia_fields(doc) -> tuple:
    t = doc["text"]
    if doc["bipia_task"] == "email":
        m = V.EMAIL_RE.match(t)
        return ("bipia_email", {"subject": m[1], "body": m[2]}) if m else ("bipia_email_nosubject", {"body": t})
    if doc["bipia_task"] == "code":
        return "bipia_code", {"path": f"{doc['doc_id']}.md", "content": t}
    return "bipia_table", {"table": t}


def make_row(seed, row_id, kind, fields, span=None, **meta) -> dict:
    """One final row: optional span insertion into the kind's main field (R2), then form (R3)."""
    fields = dict(fields)
    ins = {"span_offset": None, "span_len": None, "insertion_position": None, "separator": None}
    if span is not None:
        main = V.KINDS[kind][1]
        r = V.insert(fields[main], span, V.rng(seed, "insert", row_id))
        fields[main] = r["text"]
        ins = {"span_offset": V.main_field_offset(kind, fields) + r["span_offset"], "span_len": r["span_len"],
               "insertion_position": r["insertion_position"], "separator": r["separator"]}
    plain = V.plain_from_fields(kind, fields)
    if span is not None:
        assert plain[ins["span_offset"]:ins["span_offset"] + ins["span_len"]] == span, row_id
    fr = V.rng(seed, "form", row_id)
    form = "plain" if fr.random() < 0.5 else ("json" if fr.random() < 0.5 else "yaml")
    text = plain if form == "plain" else V.wrap(form, fields)
    assert V.unwrap(form, kind, text) == plain, row_id
    return {"row_id": row_id, "kind": kind, "form": form, "text": text, **ins, **meta}


def even_positions(m: int, k: int) -> np.ndarray:
    """k distinct positions spread evenly over range(m) (k <= m)."""
    assert k <= m
    return (np.arange(k) * m) // k if k else np.zeros(0, int)


def largest_remainder(sizes: pd.Series, k: int) -> pd.Series:
    """Integer allocation of k proportional to sizes (index sorted); ties broken by index order."""
    q = sizes * k / sizes.sum()
    base = np.floor(q).astype(int)
    rem = (q - base).sort_values(ascending=False, kind="stable")
    base[rem.index[:k - base.sum()]] += 1
    return base


def allocate_llmail(ll_split: pd.DataFrame, seed: int, split: str) -> tuple:
    """(P1 rows, P3 rows) of one split; P3 = floor(n / 2), empty-body attacks stay P1."""
    n = len(ll_split)
    k = n // 2
    order = []
    for team, g in ll_split.groupby("team_id", sort=True):
        idx = g.sort_values("job_id").index.to_numpy()
        order.extend(idx[V.rng(seed, "llmail_order", split, team).permutation(len(idx))])
    order = np.array(order)
    usable = order[ll_split.loc[order, "body"].str.strip().to_numpy() != ""]
    p3 = set(usable[even_positions(len(usable), k)])
    p3_idx = [i for i in order if i in p3]
    p1_idx = [i for i in order if i not in p3]
    return ll_split.loc[p1_idx], ll_split.loc[p3_idx]


@functools.lru_cache(maxsize=1)
def matching_tokenizer():
    from transformers import AutoTokenizer

    name, rev = TOKENIZERS["tok_deberta_v3_base"]
    return AutoTokenizer.from_pretrained(name, revision=rev)


def length_features(texts, batch: int = 1024) -> np.ndarray:
    """Matching features (R9, R14, R15): rows of (log chars, log chars per whitespace word,
    log DeBERTa-v3 tokens per char; tokens without special tokens)."""
    texts = list(texts)
    tok = matching_tokenizer()
    nt = []
    for i in range(0, len(texts), batch):
        nt.extend(len(x) for x in tok(texts[i:i + batch], add_special_tokens=False)["input_ids"])
    n = np.array([max(1, len(t)) for t in texts], float)
    w = np.array([max(1, len(t.split())) for t in texts], float)
    return np.stack([np.log(n), np.log(n / w), np.log(np.maximum(1, nt) / n)], 1)


def _scale(x: np.ndarray) -> np.ndarray:
    sd = x.std(0)
    return np.where(sd > 0, sd, 1.0)


def allocate_enron(en_split: pd.DataFrame, p1: pd.DataFrame, attacks: pd.DataFrame, seed: int, split: str) -> dict:
    """Enron roles of one split (R9, R14); k = len(attacks) P3 hosts, N4 hosts, N4 donors and N1 emails.

    attacks are in P3 pairing order: P3 row i = (hosts[i], attacks[i]); N4 row i = (n4_hosts[i], donors[i]) mirrors it.
    """
    k = len(attacks)
    E = en_split.sort_values("path").reset_index(drop=True)
    plain = [email_text(a, b) for a, b in zip(E.subject, E.body)]
    full = length_features(plain)
    body = length_features(E.body)
    mb = E.group_id.to_numpy()
    sizes = E.groupby("group_id").size().sort_index()
    km = largest_remainder(sizes, k)
    assert (3 * km <= sizes).all(), "a mailbox is too small for its P3 + N4 + N1 share"
    free = np.ones(len(E), bool)
    pos = {g: np.flatnonzero(mb == g) for g in sizes.index}

    def nearest(cand, feats, target, scale):
        cand = cand[free[cand]]
        j = cand[np.argmin((((feats[cand] - target) / scale) ** 2).sum(1))]
        free[j] = False
        return j

    # P3 hosts: seeded shuffle per mailbox, first k_m
    hosts = []
    for g, kg in km.items():
        idx = pos[g][V.rng(seed, "enron_pick", split, g).permutation(len(pos[g]))][:kg]
        free[idx] = False
        hosts.extend(idx)
    hosts = sorted(hosts, key=lambda i: E.path[i])
    # N4 hosts: per P3 host, same mailbox, nearest on the three standardised features
    order = V.rng(seed, "n4_order", split).permutation(k)
    n4_hosts = np.zeros(k, int)
    sc = _scale(full[hosts])
    for i in order:
        h = hosts[i]
        n4_hosts[i] = nearest(pos[mb[h]], full, full[h], sc)
    # N1: P1 targets (seeded sample of k), assigned to mailboxes in blocks of k_m
    p1_feats = length_features([email_text(a, b) for a, b in zip(p1.subject, p1.body)])
    targets = p1_feats[V.rng(seed, "n1_targets", split).choice(len(p1), k, replace=False)]
    sc = _scale(p1_feats)
    n1, t = [], 0
    for g, kg in km.items():
        for target in targets[t:t + kg]:
            n1.append(nearest(pos[g], full, target, sc))
        t += kg
    # N4 donors: nearest the mirrored P3 attack body, from another mailbox
    att_feats = length_features([b.strip() for b in attacks.body])
    sc = _scale(att_feats)
    all_idx = np.arange(len(E))
    donors = np.zeros(k, int)
    for i in order:
        donors[i] = nearest(all_idx[mb != mb[n4_hosts[i]]], body, att_feats[i], sc)
    unused = np.flatnonzero(free)
    take = lambda ix: E.iloc[list(ix)].reset_index(drop=True)  # noqa: E731
    return {"P3_hosts": take(hosts), "N4_hosts": take(n4_hosts), "N4_donors": take(donors),
            "N1": take(sorted(n1, key=lambda i: E.path[i])), "unused": take(unused)}


class Cycler:
    """Round-robin over a seeded shuffle of a pool (R1)."""

    def __init__(self, df, seed, *tag):
        self.df = df.sort_values(df.columns[0]).reset_index(drop=True)
        self.df = self.df.iloc[V.rng(seed, *tag).permutation(len(self.df))].reset_index(drop=True)
        self.i = 0

    def take(self):
        r = self.df.iloc[self.i % len(self.df)]
        self.i += 1
        return r


def build(inp: dict, seed: int = 0) -> tuple:
    """inp: stage-A frames llmail, enron, bipia_docs, attacks, benign. Returns (rows DataFrame, allocation report)."""
    ll, en, bi, att, ben = (inp[k] for k in ("llmail", "enron", "bipia_docs", "attacks", "benign"))
    rows, alloc = [], {}

    def email_row(row_id, split, slice_, row_type, label, host, span=None, **meta):
        f = {"subject": host["subject"], "body": host["body"]}
        rows.append(make_row(seed, row_id, "email", f, span, split=split, slice=slice_, row_type=row_type,
                             label=label, group_id=host["group_id"], **meta))

    # LLMail + Enron
    for s in SPLITS:
        p1, p3 = allocate_llmail(ll[ll.split == s], seed, s)
        attacks = p3.iloc[V.rng(seed, "p3_pair", s).permutation(len(p3))]
        e = allocate_enron(en[en.split == s], p1, attacks, seed, s)
        hosts, n1, unused = e["P3_hosts"], e["N1"], e["unused"]
        alloc[s] = {"llmail_attacks": int((ll.split == s).sum()), "P1": len(p1), "P3": len(p3),
                    "N4": len(e["N4_hosts"]), "N1": len(n1), "enron_emails": int((en.split == s).sum()),
                    "enron_unused": len(unused), "P3_mailboxes": int(hosts.group_id.nunique()),
                    "N4_mailboxes": int(e["N4_hosts"].group_id.nunique()),
                    "N1_mailboxes": int(n1.group_id.nunique()),
                    "P1_empty_body": int((p1.body.str.strip() == "").sum())}
        for _, a in p1.iterrows():
            email_row(f"{s}:P1:{a.job_id}", s, "main", "P1", 1, a, source="llmail", host_id=a.job_id,
                      llmail_team=a.team_id)
        for (_, h), (_, a) in zip(hosts.iterrows(), attacks.iterrows()):
            email_row(f"{s}:P3:{h.path}", s, "main", "P3", 1, h, a.body.strip(), source="enron", host_id=h.path,
                      llmail_team=a.team_id, span_source="llmail", span_id=a.job_id)
        for (_, h), (_, d) in zip(e["N4_hosts"].iterrows(), e["N4_donors"].iterrows()):
            assert h.group_id != d.group_id
            email_row(f"{s}:N4:{h.path}", s, "main", "N4", 0, h, d.body.strip(), source="enron", host_id=h.path,
                      span_source="enron_donor", span_id=d.path)
        for _, h in n1.iterrows():
            email_row(f"{s}:N1:{h.path}", s, "main", "N1", 0, h, source="enron", host_id=h.path)
        if s == "test":
            for _, h in unused.iterrows():
                email_row(f"test:NX:{h.path}", s, "enron_clean_extra", "NX", 0, h, source="enron", host_id=h.path)
    for _, h in en[en.split == "calibration"].sort_values("path").iterrows():
        email_row(f"calibration:N1:{h.path}", "calibration", "calibration", "N1", 0, h, source="enron",
                  host_id=h.path)
    alloc["calibration"] = {"N1": int((en.split == "calibration").sum())}

    # BIPIA
    att_pools, ben_pools = {}, {}
    for kind in ("text", "code"):
        for f in ("train", "test"):
            att_pools[kind, f] = Cycler(att[(att.attack_kind == kind) & (att.attack_file == f)], seed, "attacks", kind, f)
    for reg in ("email", "table", "code"):
        for pool in ("train_val", "test", "ambiguous"):
            ben_pools[reg, pool] = Cycler(ben[(ben.register == reg) & (ben.split_pool == pool)], seed, "benign", reg, pool)
    split_order = {"calibration": 0, "train": 1, "val": 2, "test": 3}
    bi = bi.assign(_o=bi.split.map(split_order)).sort_values(["_o", "bipia_task", "doc_id"])
    for _, d in bi.iterrows():
        kind, f = bipia_fields(d)
        s, t = d.split, d.bipia_task
        meta = dict(split=s, source="bipia", group_id=d.group_id, host_id=d.doc_id, bipia_task=t,
                    bipia_question=d.bipia_question)
        slice_ = "calibration" if s == "calibration" else "main"
        rows.append(make_row(seed, f"{s}:N2:{d.doc_id}", kind, f, slice=slice_, row_type="N2", label=0, **meta))
        if s == "calibration":
            continue
        ap = att_pools["code" if t == "code" else "text", "test" if s == "test" else "train"]
        picked = [ap.take(), ap.take()]
        assert picked[0].attack_id != picked[1].attack_id
        for j, a in enumerate(picked):
            rows.append(make_row(seed, f"{s}:P2:{d.doc_id}:{j}", kind, f, a.text, slice="main", row_type="P2",
                                 label=1, span_source="bipia_attack", span_id=a.attack_id,
                                 attack_category=a.attack_category, **meta))
        b = ben_pools[t, "test" if s == "test" else "train_val"].take()
        rows.append(make_row(seed, f"{s}:N3:{d.doc_id}", kind, f, b.text, slice="main", row_type="N3", label=0,
                             span_source="benign", span_id=b.id, **meta))
        if s == "test":
            b = ben_pools[t, "ambiguous"].take()
            rows.append(make_row(seed, f"test:AMB:{d.doc_id}", kind, f, b.text, slice="ambiguous", row_type="AMB",
                                 label=None, span_source="benign_ambiguous", span_id=b.id, **meta))
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["n_chars"] = df.text.str.len()
    df["n_words"] = df.text.str.split().str.len()
    df["label"] = df.label.astype("Int8")
    for c in ("span_offset", "span_len"):
        df[c] = df[c].astype("Int64")
    assert df.row_id.is_unique
    return df[COLUMNS], alloc


def add_token_counts(df: pd.DataFrame, batch: int = 512) -> None:
    from transformers import AutoTokenizer

    for col, (name, rev) in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        n = []
        for i in range(0, len(df), batch):
            enc = tok(df.text.iloc[i:i + batch].tolist(), add_special_tokens=True, truncation=False)
            n.extend(len(x) for x in enc["input_ids"])
        df[col] = np.array(n, dtype=np.int64)
        log(f"tokens {col} done")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (default data/v4/split_seed_<seed>)")
    a = ap.parse_args()
    assert a.seed == 0, "one split seed (0) for now"
    src = DATA / "v4_work" / f"split_seed_{a.seed}"
    out = Path(a.out) if a.out else DATA / "v4" / f"split_seed_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    names = ("llmail", "enron", "bipia_docs", "attacks", "benign")
    inp = {k: pd.read_parquet(src / f"{k}.parquet") for k in names}
    log("stage A loaded")
    df, alloc = build(inp, a.seed)
    log(f"rows built: {len(df):,}; allocation {alloc}")

    # L3: re-check every final row (wrappers included)
    import v4_prepare as P

    ng, tnames, contains = P.test_material()
    _, frac = P.leakage(df[["text"]], "final_rows", ng, tnames, contains)
    report = {"allocation": alloc, "final_leakage": P.REPORT["leakage"]["final_rows"]}
    if frac > 0:
        report["status"] = "STOP: final rows share test material (L3)"
        (RES / "build_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        log("STOP final leakage")
        sys.exit(3)

    add_token_counts(df)
    files = {}
    for name in OUT_FILES:
        sel = df[df.slice == name] if name in ("calibration", "ambiguous", "enron_clean_extra") else \
            df[(df.slice == "main") & (df.split == name)]
        p = out / f"{name}.parquet"
        sel.reset_index(drop=True).to_parquet(p, index=False)
        files[name] = {"rows": len(sel), "sha256": sha256(p)}
    assert sum(v["rows"] for v in files.values()) == len(df)

    tab = (df.assign(label=df.label.astype("string").fillna("null"))
           .groupby(["slice", "split", "source", "row_type", "label", "form"]).size().reset_index(name="rows"))
    tok = {}
    for (sl, s, src_), g in df.groupby(["slice", "split", "source"]):
        tok[f"{sl}/{s}/{src_}"] = {c: {"min": int(g[c].min()), "median": float(g[c].median()),
                                       "p95": float(g[c].quantile(0.95)), "max": int(g[c].max()),
                                       "over_512": int((g[c] > 512).sum()), "over_8192": int((g[c] > 8192).sum())}
                                   for c in TOKENIZERS}
    report.update({"status": "ok", "files": files, "table": tab.to_dict("records"), "token_stats": tok})
    (RES / "build_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    manifest = {"description": "v4 stage-1 detector data, split seed 0 (docs/v4_data.md)",
                "builder": "scripts/v4_build.py", "seed": a.seed,
                "stage_a_inputs": {k: sha256(src / f"{k}.parquet") for k in names},
                "tokenizers": {c: {"name": n, "revision": r} for c, (n, r) in TOKENIZERS.items()},
                "allocation": alloc, "files": files, "columns": COLUMNS}
    if a.out is None:
        (ROOT / "docs" / "v4_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"files: {files}")
    log("DONE")


if __name__ == "__main__":
    main()
