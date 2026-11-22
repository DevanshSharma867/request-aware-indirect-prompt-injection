"""
figures.py
==========
Figures, PNG at 300 dpi (added after plan v2, not in the registered plan).

  roc_curves.png         ROC curves of M0-M3 (seed 0) and the old V3 DeBERTa (split seed 0 run, imported scores)
                         on AD-Matched (injected rows vs every AD-Clean row) and TB-Matched
  training_loss.png      training loss per optimizer step from train_log.jsonl, M1-M3, all seeds (thin line: raw;
                         thick: running mean over 25 steps); dotted line at the epoch boundary
  threshold_transfer.png calibrated thresholds (target FPR 1% and 5%, set on the v4 calibration set) and the
                         realized FPR on each set's clean rows (TB clean = the clean rows of TB-Matched, the same rate as the TB-Clean file), per model (small dots: runs; large: mean over runs)

    .venv/bin/python scripts/analysis/figures.py
Writes the three PNGs and results/analysis/threshold_transfer.csv.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import common as C  # noqa: E402

# categorical slots in fixed order (validated: scripts of the dataviz palette, light surface); identity is also
# carried by line style / marker and a legend, since three slots are below 3:1 contrast on white
COLOR = {"M0": "#2a78d6", "M1": "#eb6834", "M2": "#1baf7a", "M3": "#eda100", C.V3: "#e87ba4"}
STYLE = {"M0": "-", "M1": "--", "M2": "-.", "M3": "-", C.V3: ":"}
MARKER = {"M0": "o", "M1": "s", "M2": "^", "M3": "D"}
INK, MUTED = "#2b2b2a", "#8a8a86"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6})


def foot(fig):
    fig.text(0.995, 0.005, C.LABEL, ha="right", va="bottom", fontsize=6, color=MUTED)


def roc(runs, stacks):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, name in zip(axes, ("AD-Matched", "TB-Matched")):
        st = stacks[name]
        for m in (*C.MODELS, C.V3):
            s = st.S[m][0]  # seed 0 (V3: the split seed 0 run)
            fpr, tpr, _ = roc_curve(st.y, s)
            from raipi.metrics import auroc
            ax.plot(fpr, tpr, STYLE[m], color=COLOR[m], lw=1.6 if m == "M3" else 1.2,
                    label=f"{m} (AUROC {auroc(st.y, s):.3f})")
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=":")
        ax.set_title(f"{name}: {int(st.y.sum())} injected, {int((st.y == 0).sum())} clean", fontsize=8, color=INK)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", fontsize=6.5, frameon=False)
    fig.suptitle("ROC curves, seed 0 (V3 DeBERTa: imported scores of its split-seed-0 run)", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    foot(fig)
    fig.savefig(C.OUT / "roc_curves.png", dpi=300)
    plt.close(fig)


def loss(runs):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    shades = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]  # one hue, light to dark: seeds 0-4
    for ax, m in zip(axes, ("M1", "M2", "M3")):
        spe = None
        for r, c in zip(runs[m], shades):
            d = pd.DataFrame([json.loads(x) for x in (r["path"] / "train_log.jsonl").read_text().splitlines()])
            ends = d[d.epoch_end.notna()] if "epoch_end" in d else d.iloc[:0]
            d = d[d.loss.notna()].drop_duplicates("global_step", keep="last").sort_values("global_step")
            ax.plot(d.global_step, d.loss, color=c, lw=0.3, alpha=0.35)
            ax.plot(d.global_step, d.loss.rolling(25, min_periods=1).mean(), color=c, lw=1.2, label=f"seed {r['seed']}")
            if len(ends):
                spe = int(ends.global_step.min())
        if spe:
            ax.axvline(spe, color=MUTED, lw=0.8, ls=":")
            ax.text(spe, 1.5, " epoch 2", color=MUTED, fontsize=6.5, va="top")
        ax.set_yscale("log")
        ax.set_title(m, fontsize=9, color=INK)
        ax.set_xlabel("optimizer step (32 rows)")
    axes[0].set_ylabel("training loss (BCE, log scale)")
    fig.legend(*axes[-1].get_legend_handles_labels(), fontsize=6.5, frameon=False, loc="upper right", ncol=5)
    fig.suptitle("Training loss per step (thin: raw; thick: running mean over 25 steps)", fontsize=9, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    foot(fig)
    fig.savefig(C.OUT / "training_loss.png", dpi=300)
    plt.close(fig)


SETS = ["calibration (sets it)", "v4 val", "v4 test", "enron_clean_extra", "AD-Clean", "TB clean"]


def realized(r, t):
    m, key = r["metrics"], f"{t}pct"
    thr = m["thresholds"][key]
    cal = r["scores"]["calibration"].score.to_numpy()
    out = {"calibration (sets it)": float((cal >= thr).mean()),
            "v4 val": m["v4"]["val"][f"calibrated_{key}"]["realized_fpr"],
            "v4 test": m["v4"]["test"][f"calibrated_{key}"]["realized_fpr"],
            "enron_clean_extra": m["false_alarms"]["enron_clean_extra"][f"flag_rate_at_{key}_threshold"]["point"],
            "AD-Clean": m["transfer"]["AD-Matched"][f"calibrated_{key}"]["realized_fpr"],
            "TB clean": m["transfer"]["TB-Matched"][f"calibrated_{key}"]["realized_fpr"]}
    # the clean rows of TB-Matched and the TB-Clean file give the same rate (checked)
    assert abs(out["TB clean"] - m["transfer"]["TB-Matched"]["tb_clean_file_fpr"][key]["point"]) < 1e-12
    return out


def transfer(runs):
    rows = [{"model": m, "seed": r["seed"], "target_fpr": t / 100, "set": s, "realized_fpr": v}
            for m in C.MODELS for r in runs[m] for t in (1, 5) for s, v in realized(r, t).items()]
    df = pd.DataFrame(rows)
    C.write_csv(df, C.OUT / "threshold_transfer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    x = np.arange(len(SETS))
    for ax, t in zip(axes, (0.01, 0.05)):
        for k, m in enumerate(C.MODELS):
            d = df[(df.model == m) & (df.target_fpr == t)]
            off = (k - 1.5) * 0.17
            for i, s in enumerate(SETS):
                v = d[d.set == s].realized_fpr.to_numpy()
                ax.scatter(np.full(len(v), i + off), np.maximum(v, 1e-4), s=6, color=COLOR[m], alpha=0.5, lw=0)
                ax.scatter(i + off, max(v.mean(), 1e-4), s=26, color=COLOR[m], marker=MARKER[m],
                           edgecolor="white", lw=0.6, label=m if i == 0 else None, zorder=3)
        ax.axhline(t, color=INK, lw=0.8, ls="--")
        ax.text(-0.45, t * 1.15, f"target {t:.0%}", ha="left", va="bottom", fontsize=6.5, color=INK)
        ax.set_yscale("log")
        ax.set_xticks(x, SETS, rotation=30, ha="right")
        ax.set_title(f"threshold calibrated for {t:.0%} FPR", fontsize=9, color=INK)
    axes[0].set_ylabel("realized FPR on clean rows (log; 0 drawn at 1e-4)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper right", ncol=4)
    fig.suptitle("Threshold transfer: target vs realized false-positive rate (small: runs; large: mean)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    foot(fig)
    fig.savefig(C.OUT / "threshold_transfer.png", dpi=300)
    plt.close(fig)
    return df


def main():
    runs = C.load_runs()
    stacks = C.build_stacks(runs, ("AD-Matched", "TB-Matched"))
    roc(runs, stacks)
    loss(runs)
    df = transfer(runs)
    print(df.groupby(["target_fpr", "set", "model"], sort=False).realized_fpr.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
