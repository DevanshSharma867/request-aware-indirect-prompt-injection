"""
tb_check.py
===========
tau-bench composition check (added after plan v2, not in the registered plan).

Injected and clean row counts per tool function in TB-Matched, and the AUROC of M0 and M3 on the rows of one tool
function (get_product_details) with the counts. M3: AUROC per run (mean, min-max over the 5 runs) and AUROC of the
seed-mean score. AUROC is on the rows of that function only, with no cluster resampling.

    .venv/bin/python scripts/analysis/tb_check.py
Writes results/analysis/tb_composition.csv and tb_check.json.
"""

import numpy as np
import pandas as pd

import common as C
from raipi.metrics import auroc

FUNCTION = "get_product_details"


def main():
    runs = C.load_runs()
    st = C.build_stacks(runs, ("TB-Matched",), v3=False)["TB-Matched"]
    m = st.meta.assign(inj=st.y)
    comp = (m.groupby("function").agg(n_injected=("inj", "sum"), n_clean=("inj", lambda x: int((x == 0).sum())))
            .assign(n_rows=lambda d: d.n_injected + d.n_clean).reset_index())
    comp["injected_share"] = comp.n_injected / comp.n_rows
    comp = comp.sort_values("n_rows", ascending=False)
    C.write_csv(comp, C.OUT / "tb_composition.csv")
    sel = (m.function == FUNCTION).to_numpy()
    y = st.y[sel]
    out = {"function": FUNCTION, "n_injected": int(y.sum()), "n_clean": int((y == 0).sum()),
           "n_all_rows": int(len(st.y)), "n_all_injected": int(st.y.sum()), "models": {}}
    for model in ("M0", "M3"):
        S = st.S[model][:, sel]
        per = [auroc(y, s) for s in S]
        out["models"][model] = {"n_runs": len(S), "auroc_mean": float(np.mean(per)), "auroc_min": float(np.min(per)),
                                "auroc_max": float(np.max(per)), "auroc_seed_mean_score": auroc(y, S.mean(axis=0)),
                                "per_run": per}
        # same two models on all of TB-Matched, for comparison
        full = [auroc(st.y, s) for s in st.S[model]]
        out["models"][model]["auroc_all_tb_matched_mean"] = float(np.mean(full))
    C.write_json(C.clean(out), C.OUT / "tb_check.json")
    print(comp.to_string(index=False))
    print(out["models"])


if __name__ == "__main__":
    main()
