"""
summary_additions.py
====================
Builds results/analysis/summary_additions.md (added after plan v2, not in the registered plan) from the outputs of
dataset_stats.py, model_details.py, length_errors.py and figures.py. Run those first.

    .venv/bin/python scripts/analysis/summary_additions.py
"""

import json

import pandas as pd

import common as C
from summary import f, table

A = C.OUT


def csv(name):
    return pd.read_csv(A / name, comment="#")


def q(r, c):
    return f"{r[c + '_median']:.0f} [{r[c + '_q25']:.0f}-{r[c + '_q75']:.0f}] {r[c + '_max']:.0f}"


def stats():
    d = csv("dataset_stats.csv")
    rows = [[r.group, r.subset, r.rows, q(r, "n_words"), q(r, "tok_deberta"), q(r, "tok_modernbert"),
             f(r.share_over_512_deberta), f(r.share_over_512_modernbert),
             f"{r.form_share_plain:.2f}/{r.form_share_json:.2f}/{r.form_share_yaml:.2f}",
             "n/a (no label)" if pd.isna(r.injected_share) else f(r.injected_share)] for _, r in d.iterrows()]
    ex = json.loads((A / "dataset_examples.json").read_text())
    e, fm = ex["enron_raw_vs_cleaned"], ex["forms"]
    fence = lambda t: ["```", t.replace("```", "'''"), "```"]
    return ["## 1. Dataset statistics", "",
            "Words = whitespace tokens; token columns: median [IQR] max, special tokens included; > 512 = share of rows "
            "with more than 512 tokens (for DeBERTa: the rows M1 cuts). Forms: plain/JSON/YAML shares. Transfer sets "
            "are split by label (AD-Matched and AD-Shift files also hold 585 / 975 clean rows that the evaluation does "
            "not use: their negatives are the AD-Clean rows).", "",
            table(["set", "rows of", "n", "words", "DeBERTa tokens", "ModernBERT tokens", "> 512 DeBERTa",
                   "> 512 ModernBERT", "plain/json/yaml", "injected share"], rows), "",
            f"### Raw Enron message vs cleaned text (`{e['path']}`)", "", f"Rule: {e['rule']}.", "",
            f"Raw ({e['raw_chars']} characters, shortened):", "", *fence(e["raw_message"]), "",
            f"Cleaned ({e['cleaned_chars']} characters; this is the text a row is built from):", "",
            *fence(e["cleaned_text"]), "",
            f"### One row in the three forms (`{fm['row_id']}`, row type {fm['row_type']}, stored as {fm['form_in_data']}; "
            "no attack text in this row)", "", "Plain:", "", *fence(fm["plain"]), "", "JSON:", "", *fence(fm["json"]), "",
            "YAML:", "", *fence(fm["yaml"]), ""]


def models():
    j = json.loads((A / "model_details.json").read_text())
    m = {r["model"]: r for r in j["models"]}
    m0 = m["M0"]
    out = ["## 2. Model details", "",
           f"**M0**: {m0['type']}; {m0['features']}; vocabulary {m0['vocabulary_size']:,} n-grams (fitted on "
           f"{m0['train_rows']:,} v4 train rows); regulariser {m0['regulariser']}; solver {m0['solver']}; "
           f"length limit {m0['length_limit']}; one deterministic run.", ""]
    keys = [("checkpoint", "checkpoint"), ("revision", "revision"), ("layers", "layers"),
            ("hidden size", "hidden_size"), ("attention heads", "attention_heads"),
            ("FFN size", "intermediate_size"), ("tokenizer vocabulary", "vocab_size_tokenizer"),
            ("parameters", "parameters"), ("length / windows", "length_setup"), ("optimizer", "optimizer"),
            ("learning rate", "learning_rate"), ("schedule", "schedule"), ("gradient clipping", "gradient_clipping"),
            ("batch size (rows)", "batch_size_rows"), ("micro-batch token budget (memory only)", "micro_batch_token_budget"),
            ("epochs", "epochs"), ("loss", "loss"), ("precision", "precision"), ("frozen layers", "frozen_layers"),
            ("checkpoint selection", "checkpoint_selection"), ("seeds", "seeds")]
    fmt = lambda v: f"{v:,}" if isinstance(v, int) and v > 9999 else str(v)
    out += [table(["", "M1", "M2", "M3"], [[k] + [fmt(m[x][c]) for x in ("M1", "M2", "M3")] for k, c in keys]), ""]
    t = pd.DataFrame(j["training_time"])
    rows = []
    for mod, g in t.groupby("model"):
        tr = g.train_wall_minutes.dropna()
        rows.append([mod, len(g), "n/a (fit + scoring of all sets: see session)" if tr.empty else
                     f"{tr.mean():.1f} [{tr.min():.1f}-{tr.max():.1f}]",
                     "n/a" if g.optimizer_loop_minutes.isna().all() else f"{g.optimizer_loop_minutes.mean():.1f}",
                     f"{g.session_minutes.mean():.1f} [{g.session_minutes.min():.1f}-{g.session_minutes.max():.1f}]",
                     g.gpu.iloc[0]])
    out += ["Training time per run (minutes, mean [min-max]). Train = run log from start of training to its end "
            "(includes the per-epoch val AUROC passes; resumed runs: sum over sessions; M3 seed 2 stopped "
            "after its first epoch and was resumed); loop = optimizer steps only (train_log.jsonl); session = last session "
            "incl. scoring every set and metrics. Per-run values: `training_time.csv`.", "",
            table(["model", "runs", "train", "loop", "session", "hardware"], rows), ""]
    return out


def lengths():
    d = csv("length_errors.csv")
    th = json.loads((A / "length_errors.json").read_text())["thresholds"]
    out = ["## 3. Recall and false-alarm rate by length (seed-mean score, calibrated 1% threshold)", "",
           "Thresholds of the seed-mean scores: " + ", ".join(f"{m} {v:.4f}" for m, v in th.items()) +
           ". Length = DeBERTa tokens incl. specials; \"cut by M1\" = more than 512 tokens. Cells: recall / "
           "false-alarm rate; n/a = no rows of that class.", ""]
    for s, g in d.groupby("set", sort=False):
        rows = []
        for (k, v), h in g.groupby(["grouping", "value"], sort=False):
            r0 = h.iloc[0]
            rows.append([k, v, int(r0.n_injected), int(r0.n_clean)] +
                        [f"{f(r.recall)} / {f(r.false_alarm_rate)}" for r in h.itertuples()])
        out += [f"### {s}", "", table(["grouping", "value", "n inj", "n clean", *h.model], rows), ""]
    a = csv("attack_style_recall.csv")
    out += ["### Recall per attack style (AD-Matched, AD-Shift)", ""]
    rows = [[s, att, int(h.n_injected.iloc[0])] + [f(r) for r in h.recall] for (s, att), h in
            a.groupby(["set", "attack"], sort=False)]
    out += [table(["set", "attack style", "n inj", *C.MODELS], rows), ""]
    return out


def figs():
    return ["## 4. Figures (300 dpi)", "",
            "- `roc_curves.png`: ROC of M0-M3 (seed 0) and the old V3 DeBERTa (split seed 0) on AD-Matched and TB-Matched",
            "- `training_loss.png`: training loss per step, M1-M3, seeds 0-4",
            "- `threshold_transfer.png`: target vs realized FPR per set and model (values in `threshold_transfer.csv`)",
            ""]


def main():
    head = [f"# Report additions ({C.LABEL})", "",
            f"**Every number and figure here was {C.LABEL}.** Local, read-only on data and runs. Scripts: "
            "`scripts/analysis/`, `scripts/demo.py`.", ""]
    (A / "summary_additions.md").write_text("\n".join(head + stats() + models() + lengths() + figs()) + "\n")


if __name__ == "__main__":
    main()
