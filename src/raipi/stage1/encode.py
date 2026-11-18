"""
encode.py
=========
Rows -> token windows for training and scoring (design limits T1-T5).

encode_rows returns, per row, the text token ids, the window starts, and (training) the window labels. Text tokens
exclude special tokens; each window gets the tokenizer's CLS/SEP at scoring and training time.
"""

from dataclasses import dataclass, field

import numpy as np

from raipi import v4data as V
from raipi.stage1 import windows as W
from raipi.stage1.model import Spec


@dataclass
class Row:
    ids: list
    starts: list
    label: int | None = None
    window_labels: list | None = None   # None for a bag (label-1 row without a span, several windows)
    span_windows: list = field(default_factory=list)   # windows holding span tokens (kept by the T4 cap)

    @property
    def n_tokens(self) -> int:
        return len(self.ids)

    @property
    def is_bag(self) -> bool:
        return self.label == 1 and self.window_labels is None


def _starts(spec: Spec, n: int) -> list:
    if spec.mode == "cut":
        return [0]
    return W.window_starts(n, spec.length, spec.stride)


def encode_rows(df, tok, spec: Spec, train: bool = False, batch: int = 256) -> list:
    """df: frame from data.load_set. For training, window labels follow T3 (amended) / T5."""
    out = []
    texts = df.text.tolist()
    for i in range(0, len(texts), batch):
        chunk = df.iloc[i:i + batch]
        need_offsets = train and spec.mode == "windows"
        enc = tok(texts[i:i + batch], add_special_tokens=False, return_offsets_mapping=need_offsets)
        for j, r in enumerate(chunk.itertuples()):
            ids = enc["input_ids"][j]
            starts = _starts(spec, len(ids))
            if not train:
                out.append(Row(ids, starts))
                continue
            label = int(r.label)
            span_tok = None
            if label == 1 and spec.mode == "windows" and len(starts) > 1 and not _isna(r.span_offset):
                plain = V.unwrap(r.form, r.kind, r.text)
                s, e = W.span_text_range(r.text, r.form, r.kind, plain, int(r.span_offset), int(r.span_len))
                span_tok = W.span_token_range(enc["offset_mapping"][j], s, e)
            if spec.mode == "cut":
                labels = [label]
            else:
                labels = W.window_labels(len(ids), spec.length, spec.stride, label, span_tok)
            span_w = []
            if span_tok is not None:
                a, b = span_tok
                span_w = [k for k, s in enumerate(starts) if min(b, s + spec.length) > max(a, s)]
            out.append(Row(ids, starts, label, labels, span_w))
    return out


def _isna(x) -> bool:
    try:
        return bool(np.isnan(x)) if isinstance(x, float) else x is None or x is __import__("pandas").NA
    except TypeError:
        return False


def window_ids(row: Row, k: int, spec: Spec, cls_id: int, sep_id: int) -> list:
    s = row.starts[k]
    return [cls_id, *row.ids[s:s + spec.length], sep_id]


def capped_windows(row: Row, cap: int | None, rng: np.random.Generator) -> list:
    """T4: indices of the windows used this epoch. All windows if cap is None or not exceeded; otherwise every window
    holding span tokens plus a seeded sample of the others up to the cap. Bags are never capped (asserted)."""
    n = len(row.starts)
    if cap is None or n <= cap:
        return list(range(n))
    assert not row.is_bag, "a bag over the window cap"
    keep = list(row.span_windows)
    rest = [k for k in range(n) if k not in set(keep)]
    take = rng.choice(len(rest), size=max(0, cap - len(keep)), replace=False)
    return sorted(keep + [rest[t] for t in take])
