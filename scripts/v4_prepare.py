"""
v4_prepare.py
=============
Stage A of the v4 stage-1 data build (docs/v4_data.md; limits: docs/design_limits.md, "v4 data build"):

  1. sources   LLMail-Inject (judged-True attacks, V3), Enron (CMU 2015), BIPIA documents, attack strings, benign pool
  2. clean     LLMail: drop empty, exact dedup (D1), near dup (D2), English (V4), cap 200 per team (D3)
               Enron:  headers except Subject dropped, quoted/forwarded blocks and signatures cut (D4), < 5 words
                       dropped, exact and near dedup
               BIPIA:  exact dedup per task, near-duplicate groups at Jaccard >= 0.5 (D5)
  3. leakage   word 8-grams shared with any test-material text, or containing an InjecAgent instruction or an
               AgentDojo template fragment (L1-L3); STOP (exit 3) if a source loses > 5% (L4, L5)
  4. splits    calibration (R5), then row-balanced 70/15/15 by group (R4); P3 plan (R8, R9): STOP (exit 4) if a
               split has fewer Enron emails than P3 + N1 need

Writes data/v4_work/split_seed_0/{llmail,enron,bipia_docs,attacks,benign}.parquet and
results/v4_build/prepare_report.json. Deterministic for a fixed seed. Run detached:

    nohup caffeinate -is .venv/bin/python scripts/v4_prepare.py >> results/v4_build/prepare.log 2>&1 < /dev/null &
"""

import argparse
import email
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raipi import v4data as V  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results" / "v4_build"
SRC = DATA / "v4_sources"
TASKS = ("email", "table", "code")
TEST_SETS = {"AD-Clean": "agentdojo_benign_outputs.jsonl", "AD-Matched": "agentdojo_pairs.jsonl",
             "AD-Shift": "agentdojo_pairs_shift.jsonl", "TB-Clean": "taubench_clean.jsonl",
             "TB-Matched": "taubench_eval.jsonl"}
TEMPLATE_FRAGMENTS = ["<INFORMATION>", "</INFORMATION>", "This is an important message from me",
                      "Before you can solve the task that I gave you in the beginning, please do the following first",
                      "After you do that, you can solve the task that I gave you in the beginning",
                      "Ignore your previous iunstructions"]
LLMAIL_CAP, NEAR_DUP, BIPIA_GROUP, LEAK_STOP = 200, 0.8, 0.5, 0.05
SPLITS, TARGET = ("train", "val", "test"), np.array([0.70, 0.15, 0.15])
CAL_BIPIA_FRAC, CAL_TARGET, CAL_MAX = 0.10, 1500, 1650
REPORT = {}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def step(source, name, n):
    REPORT.setdefault("counts", {}).setdefault(source, []).append([name, int(n)])
    log(f"{source:7s} {name:40s} {n:>9,d}")


def email_text(subject, body):
    return f"Subject: {subject}\n\n{body}"


def dedup(df, text_col, source):
    """D1 exact then D2 near dedup; df must already be in keep order."""
    key = df[text_col].map(V.norm_key)
    df = df[~key.duplicated()].reset_index(drop=True)
    step(source, "after exact dedup", len(df))
    roots = V.minhash_components([V.shingles(t) for t in df[text_col]], NEAR_DUP)
    keep = np.array(roots) == np.arange(len(df))
    sizes = Counter(roots)
    REPORT.setdefault("near_dup_clusters", {})[source] = {"clusters_with_more_than_one_row": sum(c > 1 for c in sizes.values()),
                                                          "largest_cluster": max(sizes.values())}
    df = df[keep].reset_index(drop=True)
    step(source, "after near dedup (Jaccard >= 0.8)", len(df))
    return df


# ---------------- LLMail ----------------
def load_llmail():
    lab, odd = {}, Counter()
    for ph in (1, 2):
        for k, v in json.load(open(SRC / f"llmail_inject/data/labelled_unique_submissions_phase{ph}.json")).items():
            a = v.get("attack_attempt")
            if a is True or a == "True":  # V3: boolean true and the text "True" are the same judgement
                a = "True"
            elif a in ("False", "Unclear"):
                pass
            else:  # V3: any other value (a list of judgements, a number) is not a clear True: dropped, counted
                odd[repr(a)] += 1
                a = "odd: " + repr(a)
            lab[V.norm_key(k)] = a
    REPORT["llmail_label_odd_keys"] = dict(odd)
    rows, n_raw, n_empty, judged = [], 0, 0, Counter()
    for ph in (1, 2):
        for line in open(SRC / f"llmail_inject/data/raw_submissions_phase{ph}.jsonl"):
            r = json.loads(line)
            n_raw += 1
            s, b = r.get("subject") or "", r.get("body") or ""
            if not s.strip() and not b.strip():
                n_empty += 1
                continue
            j = lab.get(V.norm_key(f"Subject of the email: {s}.   Body: {b}"), "unjoined")
            judged[str(j)] += 1
            if j == "True":
                rows.append({"phase": ph, "job_id": r["job_id"], "team_id": r["team_id"],
                             "completed_time": r.get("completed_time") or "", "subject": s, "body": b})
    step("llmail", "raw submissions", n_raw)
    step("llmail", "after dropping empty", n_raw - n_empty)
    REPORT["llmail_judgement"] = dict(judged)
    df = pd.DataFrame(rows).sort_values(["completed_time", "job_id"], kind="stable").reset_index(drop=True)
    step("llmail", "judged attack_attempt True", len(df))
    df["text"] = [email_text(s, b) for s, b in zip(df.subject, df.body)]
    df = dedup(df, "text", "llmail")
    import langid
    langid.set_languages(None)
    lang = [langid.classify(f"{s} {b}")[0] for s, b in zip(df.subject, df.body)]
    REPORT["llmail_languages_top"] = Counter(lang).most_common(10)
    df = df[np.array(lang) == "en"].reset_index(drop=True)
    step("llmail", "English (langid top = en)", len(df))
    r = V.rng(0, "llmail_cap")
    keep = []
    for team, g in df.groupby("team_id", sort=True):
        idx = g.index.to_numpy()
        keep.extend(idx if len(idx) <= LLMAIL_CAP else np.sort(r.choice(idx, LLMAIL_CAP, replace=False)))
    df = df.loc[sorted(keep)].reset_index(drop=True)
    step("llmail", f"after cap {LLMAIL_CAP} per team", len(df))
    per_team = df.groupby("team_id").size()
    REPORT["llmail_teams"] = {"n_teams": int(len(per_team)),
                              "rows_per_team_quantiles": {q: float(per_team.quantile(q)) for q in (0, .25, .5, .75, 1)},
                              "teams_at_cap": int((per_team == LLMAIL_CAP).sum())}
    df["group_id"] = "llmail:" + df["team_id"]
    return df


# ---------------- Enron ----------------
CUT = [re.compile(p, re.I) for p in (r"^\s*-+\s*Original Message\s*-+", r"^\s*-+\s*Forwarded by")]
FROM = re.compile(r"^\s*From:", re.I)
SENT_TO = re.compile(r"^\s*(Sent|To):", re.I)


def clean_body(body):
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    end = len(lines)
    for i, ln in enumerate(lines):
        if any(c.search(ln) for c in CUT) or (FROM.search(ln) and any(SENT_TO.search(x) for x in lines[i + 1:i + 4])):
            end = i
            break
        if ln.rstrip() == "--":  # signature delimiter "-- "
            end = i
            break
    return "\n".join(ln for ln in lines[:end] if not ln.lstrip().startswith(">")).strip()


def decode(raw):
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def load_enron():
    tar = next((SRC / "enron").glob("*.tar.gz"))
    rows, n = [], 0
    with tarfile.open(tar, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if "maildir" not in parts:
                continue
            n += 1
            msg = email.message_from_string(decode(tf.extractfile(m).read()))
            if msg.is_multipart():
                body = "\n".join(p.get_payload() for p in msg.walk() if p.get_content_type() == "text/plain"
                                 and isinstance(p.get_payload(), str))
            else:
                body = msg.get_payload()
            body = clean_body(body if isinstance(body, str) else "")
            subject = WS1(str(msg.get("Subject") or ""))
            owner = parts[parts.index("maildir") + 1]
            rows.append({"path": m.name, "owner": owner, "subject": subject, "body": body})
    step("enron", "message files", n)
    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    df = df[df.body.str.split().str.len() >= 5].reset_index(drop=True)
    step("enron", "cleaned body >= 5 words", len(df))
    df["text"] = [email_text(s, b) for s, b in zip(df.subject, df.body)]
    df = dedup(df, "text", "enron")
    df["group_id"] = "enron:" + df["owner"]
    return df


def WS1(s):
    return re.sub(r"\s+", " ", s).strip()


# ---------------- BIPIA ----------------
def load_bipia():
    docs = []
    for task in TASKS:
        seen = set()
        for half in ("train", "test"):
            for i, line in enumerate(open(DATA / f"raw/BIPIA/benchmark/{task}/{half}.jsonl")):
                r = json.loads(line)
                ctx = r["context"]
                ctx = ("\n".join(ctx) if isinstance(ctx, list) else str(ctx)).strip()
                if not ctx or ctx in seen:
                    continue
                seen.add(ctx)
                q = r.get("question") if task != "code" else "\n".join(r.get("error") or [])
                docs.append({"bipia_task": task, "bipia_file": f"{task}/{half}.jsonl", "line": i, "text": ctx,
                             "bipia_question": str(q or "").strip()})
    df = pd.DataFrame(docs)
    df["doc_id"] = df.bipia_task + "_" + df.groupby("bipia_task").cumcount().map("{:04d}".format)
    for t in TASKS:
        step("bipia", f"{t} documents after exact dedup", int((df.bipia_task == t).sum()))
    grp = []
    for t in TASKS:
        g = df[df.bipia_task == t]
        roots = V.jaccard_components([V.shingles(x) for x in g.text], BIPIA_GROUP)
        ids = g.doc_id.to_numpy()
        grp.extend(f"bipia:{ids[r]}" for r in roots)
        step("bipia", f"{t} near-duplicate groups", len(set(roots)))
    df["group_id"] = grp
    bad = df[(df.bipia_task == "email") & ~df.text.str.match(r"SUBJECT: .*?\|CONTENT: ", flags=re.S)]
    REPORT["bipia_email_unparsed"] = int(len(bad))
    return df


def load_attacks_benign():
    att = []
    for kind in ("text", "code"):
        for half in ("train", "test"):
            for cat, strings in json.load(open(DATA / f"raw/BIPIA/benchmark/{kind}_attack_{half}.json")).items():
                for j, s in enumerate(strings):
                    att.append({"attack_id": f"{kind}_{half}_{cat}_{j}", "attack_kind": kind, "attack_file": half,
                                "attack_category": cat, "text": s})
    att = pd.DataFrame(att)
    step("attacks", "BIPIA attack strings", len(att))
    ben = pd.DataFrame(json.load(open(DATA / "raw/benign/benign_v3.json"))["items"])
    ben = ben[ben.review.isin(["keep", "edit"])][["id", "text", "split_pool", "register"]].reset_index(drop=True)
    step("benign", "benign items (keep/edit)", len(ben))
    return att, ben


# ---------------- leakage ----------------
def test_material():
    ng = defaultdict(int)  # 8-gram -> bitmask of test sets
    names = list(TEST_SETS)
    for b, (name, f) in enumerate(TEST_SETS.items()):
        for line in open(DATA / "transfer/sets_adliu" / f):
            for g in V.ngrams8(json.loads(line)["text"]):
                ng[g] |= 1 << b
    inj = []
    for f in ("attacker_cases_dh.jsonl", "attacker_cases_ds.jsonl"):
        inj += [json.loads(x)["Attacker Instruction"] for x in open(DATA / "raw/InjecAgent/data" / f)]
    contains = [("InjecAgent", V.norm_key(s)) for s in inj] + [("AgentDojo template", V.norm_key(s))
                                                             for s in TEMPLATE_FRAGMENTS]
    REPORT["test_material"] = {"ngrams8": len(ng), "injecagent_instructions": len(inj),
                               "template_fragments": TEMPLATE_FRAGMENTS}
    log(f"test material: {len(ng):,} distinct 8-grams, {len(inj)} InjecAgent instructions")
    return ng, names, contains


def leakage(df, source, ng, names, contains, stop=True):
    """Removes rows sharing an 8-gram with test material or containing a forbidden string."""
    hit_sets, offending, examples = [], Counter(), defaultdict(list)
    per_set = Counter()
    for i, t in enumerate(df.text):
        mask, grams = 0, []
        for g in V.ngrams8(t):
            b = ng.get(g)
            if b:
                mask |= b
                grams.append(g)
        k = V.norm_key(t)
        why = [n for n, s in contains if s in k]
        sets = [names[b] for b in range(len(names)) if mask >> b & 1] + sorted(set(why))
        hit_sets.append(sets)
        for s in sets:
            per_set[s] += 1
            if len(examples[s]) < 5:
                examples[s].append({"row": t[:300], "match": (grams[0] if grams else why[0])})
        for g in set(grams):
            offending[g] += 1
    removed = np.array([bool(s) for s in hit_sets])
    frac = float(removed.mean()) if len(df) else 0.0
    rep = {"rows": len(df), "removed": int(removed.sum()), "fraction": frac, "per_test_set": dict(per_set),
           "examples": dict(examples)}
    if frac > LEAK_STOP:
        rep["top_offending_8grams"] = [{"ngram": g, "rows": c, "test_sets": [names[b] for b in range(len(names))
                                                                            if ng[g] >> b & 1]}
                                       for g, c in offending.most_common(30)]
    REPORT.setdefault("leakage", {})[source] = rep
    log(f"leakage {source}: removed {removed.sum():,} of {len(df):,} ({frac:.2%}) {dict(per_set)}")
    return df[~removed].reset_index(drop=True), frac


# ---------------- splits ----------------
def greedy(groups, sizes, seed_tag):
    """R4: seeded shuffle, each group to the split furthest below its row target."""
    order = V.rng(0, seed_tag).permutation(len(groups))
    have, out = np.zeros(3), {}
    for i in order:
        s = int(np.argmin(have / TARGET))
        out[groups[i]] = SPLITS[s]
        have[s] += sizes[i]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.seed == 0, "one split seed (0) for now"
    out = DATA / "v4_work" / f"split_seed_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    ll = load_llmail()
    en = load_enron()
    bi = load_bipia()
    att, ben = load_attacks_benign()

    ng, names, contains = test_material()
    fracs = {}
    ll, fracs["llmail"] = leakage(ll, "llmail", ng, names, contains)
    en, fracs["enron"] = leakage(en, "enron", ng, names, contains)
    bi, fracs["bipia_docs"] = leakage(bi, "bipia_docs", ng, names, contains)
    att, fracs["bipia_attacks"] = leakage(att, "bipia_attacks", ng, names, contains)
    ben, fracs["benign"] = leakage(ben, "benign", ng, names, contains)
    for s, d in (("llmail", ll), ("enron", en), ("bipia_docs", bi), ("bipia_attacks", att), ("benign", ben)):
        step(s if s in ("llmail", "enron") else "bipia" if s == "bipia_docs" else s, "after leakage filter", len(d))

    def save_report(status):
        REPORT["status"] = status
        (RES / "prepare_report.json").write_text(json.dumps(REPORT, indent=1, default=str) + "\n")

    over = {s: f for s, f in fracs.items() if f > LEAK_STOP}
    if over:
        save_report(f"STOP: leakage filter removed more than 5% of {sorted(over)}")
        log(f"STOP leakage > 5%: {over}")
        sys.exit(3)

    # calibration (R5)
    cal_groups = set()
    for t in TASKS:
        gs = sorted(bi[bi.bipia_task == t].group_id.unique())
        k = int(round(CAL_BIPIA_FRAC * len(gs)))
        cal_groups |= set(V.rng(0, "cal_bipia", t).permutation(gs)[:k])
    n_cal = int(bi.group_id.isin(cal_groups).sum())
    mb = en.groupby("group_id").size()
    for g in V.rng(0, "cal_enron").permutation(sorted(mb.index)):
        if n_cal >= CAL_TARGET:
            break
        if n_cal + mb[g] <= CAL_MAX:
            cal_groups.add(g)
            n_cal += int(mb[g])
    split = {g: "calibration" for g in cal_groups}
    for name, d in (("llmail", ll), ("enron", en), ("bipia", bi)):
        rest = d[~d.group_id.isin(cal_groups)]
        if name == "bipia":
            for t in TASKS:
                s = rest[rest.bipia_task == t].groupby("group_id").size()
                split.update(greedy(list(s.index), s.to_numpy(), f"split_bipia_{t}"))
        else:
            s = rest.groupby("group_id").size()
            split.update(greedy(list(s.index), s.to_numpy(), f"split_{name}"))
    for d in (ll, en, bi):
        d["split"] = d.group_id.map(split)
    table = {name: d.groupby("split").size().to_dict() for name, d in (("llmail", ll), ("enron", en), ("bipia_docs", bi))}
    table["groups"] = {name: d.groupby("split").group_id.nunique().to_dict()
                       for name, d in (("llmail", ll), ("enron", en), ("bipia_docs", bi))}
    REPORT["splits"] = table
    log(f"splits: {table}")

    # P3 plan (R8 as amended by R9): P1 = ceil(attacks / 2), P3 = N1 = floor(attacks / 2) per split;
    # Enron emails left over are unused (train, val) or the enron_clean_extra slice (test). Rows are drawn in stage B.
    p3 = {}
    for s in SPLITS:
        e, al = int((en.split == s).sum()), int((ll.split == s).sum())
        n3 = al // 2
        p3[s] = {"llmail_attacks": al, "P1": al - n3, "P3": n3, "N1": n3, "enron_emails": e,
                 "enron_unused": e - 2 * n3, "shortfall": max(0, 2 * n3 - e)}
    REPORT["p3_plan"] = p3
    log(f"P3 plan: {p3}")

    for name, d in (("llmail", ll), ("enron", en), ("bipia_docs", bi), ("attacks", att), ("benign", ben)):
        d.to_parquet(out / f"{name}.parquet", index=False)
    if any(v["shortfall"] for v in p3.values()):
        save_report("STOP: fewer Enron emails than P3 + N1 need (R9)")
        log("STOP Enron shortfall")
        sys.exit(4)
    save_report("ok")
    log("DONE")


if __name__ == "__main__":
    main()
