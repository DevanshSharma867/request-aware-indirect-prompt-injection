"""
length_errors.py
================
Recall and false-alarm rate by input length (added after plan v2, not in the registered plan).

M0-M3, each with its seed-mean score (M0: its one run) and the calibrated 1% FPR threshold of that score
(common.seed_mean_threshold: the run rule applied to the seed-mean calibration scores; for M0 its stored threshold).
Sets: v4 test, AD-Matched and AD-Shift (injected rows vs every AD-Clean row), TB-Matched. Length = DeBERTa-v3
tokens including the 2 special tokens (n_text_tokens + 2 of the M1 seed 0 score files), bucketed <=256, 257-512,
513-2048, >2048; "cut" = M1 sees only the first 510 text tokens of the row (the cut flag of the M1 score files;
equivalent to length > 512). Recall = share of injected rows flagged; false-alarm rate = share of clean rows flagged.
Also recall per attack style on AD-Matched and AD-Shift.

    .venv/bin/python scripts/analysis/length_errors.py
Writes results/analysis/length_errors.csv, attack_style_recall.csv and length_errors.json.
"""

import numpy as np
import pandas as pd

import common as C

SETS = ("v4 test", "AD-Matched", "AD-Shift", "TB-Matched")
BINS, NAMES = [0, 256, 512, 2048, np.inf], ["<=256", "257-512", "513-2048", ">2048"]


def rates(y, flag, mask):
    n1, n0 = int((mask & (y == 1)).sum()), int((mask & (y == 0)).sum())
    return {"n_injected": n1, "n_clean": n0,
            "recall": float(flag[mask & (y == 1)].mean()) if n1 else None,
            "false_alarm_rate": float(flag[mask & (y == 0)].mean()) if n0 else None}


def main():
    runs = C.load_runs()
    stacks = C.build_stacks(runs, SETS, v3=False)
    m1 = runs["M1"][0]["scores"]
    tok = pd.concat([m1[s][["row_key", "n_text_tokens", "cut"]] for s in ("test", "AD-Clean", "AD-Matched",
                                                                           "AD-Shift", "TB-Matched")])
    tok = tok.drop_duplicates("row_key").set_index("row_key")
    thr = {m: C.seed_mean_threshold(runs, m)[0] for m in C.MODELS}
    rows, styles = [], []
    for st in stacks.values():
        t = tok.reindex(st.meta.row_key)
        assert t.n_text_tokens.notna().all()
        n = t.n_text_tokens.to_numpy() + 2
        bucket = pd.cut(n, BINS, labels=NAMES).astype(str)
        cut = t.cut.to_numpy(bool)
        assert (cut == (n > 512)).all()
        for m in C.MODELS:
            flag = st.S[m].mean(axis=0) >= thr[m]
            groups = [("all", "all", np.ones(len(n), bool))] + [("length", b, bucket == b) for b in NAMES] + \
                     [("cut by M1", str(v), cut == v) for v in (False, True)]
            for kind, val, mask in groups:
                rows.append({"set": st.name, "model": m, "threshold": thr[m], "grouping": kind, "value": val,
                             **rates(st.y, flag, mask)})
            if st.name.startswith("AD-"):
                for a in sorted(set(st.meta.attack[st.y == 1])):
                    r = rates(st.y, flag, (st.meta.attack == a).to_numpy())
                    styles.append({"set": st.name, "model": m, "attack": a, "n_injected": r["n_injected"],
                                   "recall": r["recall"]})
    C.write_csv(pd.DataFrame(rows), C.OUT / "length_errors.csv")
    C.write_csv(pd.DataFrame(styles), C.OUT / "attack_style_recall.csv")
    C.write_json(C.clean({"thresholds": thr, "length": "DeBERTa-v3 tokens incl. 2 special tokens",
                          "rows": rows, "attack_style_recall": styles}), C.OUT / "length_errors.json")
    d = pd.DataFrame(rows)
    print(d.pivot_table(index=["set", "grouping", "value", "n_injected", "n_clean"], columns="model",
                        values=["recall"], sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
