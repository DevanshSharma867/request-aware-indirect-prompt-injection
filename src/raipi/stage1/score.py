"""
score.py
========
Scoring: P(label 1) per row = max over the row's windows of sigmoid(logit) (T2, T5); M1 sees only its first window
(T1). Every window of every row is scored (T6: no cap, nothing skipped). Windows are sorted by length and packed into
batches of at most `token_budget` padded tokens; scores do not depend on the batching (tested, within 1e-5).
"""

import numpy as np
import pandas as pd
import torch

from raipi.stage1.encode import window_ids
from raipi.stage1.model import Spec, autocast


def pack(lengths, token_budget: int) -> list:
    """Batches (lists of indices) of items sorted by length, longest first; padded size <= token_budget unless one
    item alone is longer."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    batches, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lengths[i])
        if cur and m * (len(cur) + 1) > token_budget:
            batches.append(cur)
            cur, m = [], lengths[i]
        cur.append(int(i))
        cur_max = m
    if cur:
        batches.append(cur)
    return batches


def collate(seqs: list, pad_id: int, device) -> tuple:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def window_logits(model, seqs: list, pad_id: int, token_budget: int, precision: str, device) -> np.ndarray:
    """Logit of each sequence (eval mode, no dropout)."""
    model.eval()
    out = np.zeros(len(seqs), dtype=np.float64)
    for b in pack([len(s) for s in seqs], token_budget):
        ids, mask = collate([seqs[i] for i in b], pad_id, device)
        with autocast(precision, device):
            logits = model(input_ids=ids, attention_mask=mask).logits
        out[b] = logits.float().squeeze(-1).cpu().numpy()
    return out


def score_rows(model, rows: list,  # rows: encode.Row objects
               spec: Spec, tok, token_budget: int, precision: str = "fp32",
               device=torch.device("cpu")) -> pd.DataFrame:
    seqs, owner = [], []
    for i, r in enumerate(rows):
        for k in range(len(r.starts)):
            seqs.append(window_ids(r, k, spec, tok.cls_token_id, tok.sep_token_id))
            owner.append(i)
    logits = window_logits(model, seqs, tok.pad_token_id, token_budget, precision, device)
    probs = 1.0 / (1.0 + np.exp(-logits))
    owner = np.asarray(owner)
    score = np.full(len(rows), -np.inf)
    np.maximum.at(score, owner, probs)
    return pd.DataFrame({"score": score, "n_text_tokens": [r.n_tokens for r in rows],
                         "n_windows": [len(r.starts) for r in rows],
                         "cut": [spec.mode == "cut" and r.n_tokens > spec.length for r in rows]})


def max_over_windows(window_scores, owner, n_rows) -> np.ndarray:
    s = np.full(n_rows, -np.inf)
    np.maximum.at(s, np.asarray(owner), np.asarray(window_scores, dtype=float))
    return s
