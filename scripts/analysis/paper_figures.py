"""
paper_figures.py
================
Figures of the course report in paper style (vector PDF, serif font, 8 pt, one colour per model, no titles or notes
inside the figures). All inputs are result files; no number is computed here that the analysis scripts do not
already write, except the ROC curves (from the per-row scores of the seed-0 runs) and the loss curves (from each
run's training log).

  auroc_bars.pdf        AUROC per model and set, mean over runs with min-max (results/stage1/<run>/metrics.json,
                        results/stage1_table.json)
  confusion.pdf         2x2 confusion matrices, M0 and M3 on v4 test and AD-Matched at the calibrated 1% threshold,
                        counts = mean over runs (results/analysis/classification.json)
  threshold_transfer.pdf realized FPR at the 1% target per set and model (results/analysis/threshold_transfer.csv)
  training_loss.pdf     training loss of M1-M3, seeds 0-4 (results/stage1/<run>/train_log.jsonl)
  roc_curves.pdf        ROC curves, seed 0 of M0-M3 and the split-seed-0 old V3 DeBERTa, AD-Matched and TB-Matched

    .venv/bin/python scripts/analysis/paper_figures.py      (writes report/figures/*.pdf)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import common as C  # noqa: E402

F = C.ROOT / "report" / "figures"
COL = 3.45                       # IEEE two-column width, inches
NAME = {"M0": "TF-IDF", "M1": "DeBERTa-512", "M2": "DeBERTa-windows", "M3": "ModernBERT", C.V3: "V3 DeBERTa (old)"}
COLOR = {"M0": "#d9d9d9", "M1": "#a6a6a6", "M2": "#6e6e6e", "M3": "#1a1a1a", C.V3: "#ffffff"}  # greyscale (print)
LINE = {"M0": "#8c8c8c", "M1": "#5a5a5a", "M2": "#3a3a3a", "M3": "#000000", C.V3: "#b0b0b0"}
HATCH = {"M0": "", "M1": "", "M2": "", "M3": "", C.V3: "////"}
STYLE = {"M0": "-", "M1": "--", "M2": "-.", "M3": "-", C.V3: ":"}
MARK = {"M0": "o", "M1": "s", "M2": "^", "M3": "D"}
INK, GRID = "#000000", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.facecolor": "white", "figure.facecolor": "white", "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "legend.frameon": False})


def save(fig, name):
    fig.savefig(F / name)
    plt.close(fig)


def auroc_bars(runs, table):
    sets = ("v4 test", "BIPIA test", "AD-Matched", "AD-Shift", "TB-Matched")
    vals = {m: {s: [] for s in sets} for m in C.MODELS}
    for m, rs in runs.items():
        for r in rs:
            mt = r["metrics"]
            vals[m]["v4 test"].append(mt["v4"]["test"]["auroc"]["point"])
            vals[m]["BIPIA test"].append(mt["v4"]["test"]["per_source"]["bipia"]["auroc"]["point"])
            for s in sets[2:]:
                vals[m][s].append(mt["transfer"][s]["auroc"]["point"])
    old = [v for k, v in table["imported"].items() if k.startswith("old-deberta 2")]
    vals[C.V3] = {s: ([o[s] for o in old] if s in sets[2:] else []) for s in sets}
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    w = 0.16
    for k, m in enumerate((*C.MODELS, C.V3)):
        for i, s in enumerate(sets):
            v = np.asarray(vals[m][s], float)
            if not len(v):
                continue
            x = i + (k - 2) * w
            ax.bar(x, v.mean(), w * 0.9, color=COLOR[m], hatch=HATCH[m], edgecolor="black", linewidth=0.4,
                   label=NAME[m] if i == 2 else None, zorder=2)
            if len(v) > 1:
                ax.plot([x, x], [v.min(), v.max()], color=INK, lw=0.7, zorder=3)
    ax.set_xticks(range(len(sets)), ["v4 test", "BIPIA\ntest", "AD-\nMatched", "AD-\nShift", "TB-\nMatched"])
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("AUROC")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.0, columnspacing=0.8,
              borderaxespad=0.1)
    save(fig, "auroc_bars.pdf")


def confusion():
    c = json.loads((C.OUT / "classification.json").read_text())["sets"]
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.45))
    for row, m in enumerate(("M0", "M3")):
        for col, s in enumerate(("v4 test", "AD-Matched")):
            ax = axes[row, col]
            r = c[s]["models"][m]["cal1"]
            mat = np.array([[r["TN"]["mean"], r["FP"]["mean"]], [r["FN"]["mean"], r["TP"]["mean"]]])
            share = mat / mat.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Greys", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    v = mat[i, j]
                    ax.text(j, i, f"{v:.0f}" if m == "M0" else f"{v:.1f}", ha="center", va="center", fontsize=9,
                            color="white" if share[i, j] > 0.6 else INK)
            ax.grid(False)
            ax.set_xticks([0, 1], ["not flagged", "flagged"] if row == 1 else ["", ""])
            ax.set_yticks([0, 1], ["clean", "injected"] if col == 0 else ["", ""])
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{NAME[m]}, {s}", pad=3)
    fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.4)
    save(fig, "confusion.pdf")


def threshold_transfer():
    d = pd.read_csv(C.OUT / "threshold_transfer.csv", comment="#")
    d = d[d.target_fpr == 0.01]
    sets = ["calibration (sets it)", "v4 val", "v4 test", "enron_clean_extra", "AD-Clean", "TB clean"]
    labels = ["calibration", "v4 val", "v4 test", "Enron extra", "AD-Clean", "TB clean"]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for k, m in enumerate(C.MODELS):
        g = d[d.model == m]
        off = (k - 1.5) * 0.16
        for i, s in enumerate(sets):
            v = np.maximum(g[g.set == s].realized_fpr.to_numpy(), 1e-4)
            ax.scatter(np.full(len(v), i + off), v, s=5, color=LINE[m], alpha=0.45, lw=0, zorder=2)
            ax.scatter(i + off, v.mean(), s=20, color=LINE[m], marker=MARK[m], edgecolor="black", lw=0.4,
                       label=NAME[m] if i == 0 else None, zorder=3)
    ax.axhline(0.01, color=INK, lw=0.7, ls="--", zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(7e-5, 0.6)
    ax.set_xticks(range(len(sets)), labels, rotation=25, ha="right")
    ax.set_ylabel("realized FPR (log)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.1)
    save(fig, "threshold_transfer.pdf")


def training_loss(runs):
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.0), sharey=True)
    for ax, m in zip(axes, ("M1", "M2", "M3")):
        for k, r in enumerate(runs[m]):
            d = pd.DataFrame([json.loads(x) for x in (r["path"] / "train_log.jsonl").read_text().splitlines()])
            d = d[d.loss.notna()].drop_duplicates("global_step", keep="last").sort_values("global_step")
            ax.plot(d.global_step, d.loss.rolling(25, min_periods=1).mean(), color=LINE[m], lw=0.7,
                    alpha=0.35 + 0.13 * k)
        ax.set_yscale("log")
        ax.set_xticks([0, 800, 1600])
        ax.set_title(NAME[m], fontsize=7.5, pad=2)
        ax.set_xlabel("step")
    axes[0].set_ylabel("training loss")
    fig.tight_layout(pad=0.2, w_pad=0.3)
    save(fig, "training_loss.pdf")


def roc(runs):
    from raipi.metrics import auroc
    stacks = C.build_stacks(runs, ("AD-Matched", "TB-Matched"))
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.15), sharey=True)
    for ax, name in zip(axes, ("AD-Matched", "TB-Matched")):
        st = stacks[name]
        for m in (*C.MODELS, C.V3):
            s = st.S[m][0]
            fpr, tpr, _ = roc_curve(st.y, s)
            ax.plot(fpr, tpr, STYLE[m], color=LINE[m], lw=0.9, label=f"{NAME[m]} {auroc(st.y, s):.3f}")
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.5, ls=":")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("false positive rate")
        ax.text(0.97, 0.03, name, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
    axes[0].set_ylabel("true positive rate")
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles, [NAME[m] for m in (*C.MODELS, C.V3)], ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.98), handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    save(fig, "roc_curves.pdf")


def main():
    F.mkdir(parents=True, exist_ok=True)
    runs = C.load_runs()
    table = json.loads((C.ROOT / "results" / "stage1_table.json").read_text())
    auroc_bars(runs, table)
    confusion()
    threshold_transfer()
    training_loss(runs)
    roc(runs)
    print("ok")


if __name__ == "__main__":
    main()
