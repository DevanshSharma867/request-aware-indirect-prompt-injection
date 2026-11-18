"""
windows.py
==========
Length rules of the stage-1 detector (docs/design_limits.md T1-T7).

  window_starts      T2/T5 window starts: windows of L text tokens, stride S, last window ends at the last token
  span_text_range    character range of an inserted span in the final (plain, JSON or YAML) text of a v4 row
  span_token_range   token indices of that span (tokens whose characters overlap it)
  window_labels      T3 (amended 2026-11-18) label of each window: 1, 0 or -1 (left out of the loss)
  encode_windows     token ids of each window with the model's special tokens added

Text tokens exclude special tokens; a window of L text tokens becomes L + 2 model tokens.
"""

import json

import numpy as np

from raipi import v4data as V

M1_TEXT_TOKENS = 510                      # 512 with specials (T1)
M2_TEXT_TOKENS, M2_STRIDE = 510, 384      # T2
M3_TEXT_TOKENS, M3_STRIDE = 8190, 7166    # T5: 8,192 with specials, 1,024-token overlap
IGNORE = -1


def window_starts(n: int, length: int, stride: int) -> list:
    """Starts of windows [s, s + length) covering range(n); the last window ends at n. One window if n <= length."""
    if length <= 0 or stride <= 0 or stride > length:
        raise ValueError("need 0 < stride <= length")
    if n <= length:
        return [0]
    starts = list(range(0, n - length, stride))
    starts.append(n - length)
    return starts


# ---------- span offsets in the final text ----------
def _literal_pos(value: str, a: int, pad: int = 2) -> int:
    """Offset, inside our YAML literal block body, of character a of value (V._yaml_scalar's layout)."""
    lines = value.split("\n")
    k = value.count("\n", 0, a)
    line_start = value.rfind("\n", 0, a) + 1
    off = sum((pad + len(ln) if ln else 0) + 1 for ln in lines[:k])
    return off + (pad if lines[k] else 0) + (a - line_start)


def span_text_range(text: str, form: str, kind: str, plain: str, span_offset: int, span_len: int) -> tuple:
    """(start, end) of the span in `text`, the row's final text. span_offset/span_len refer to `plain`, the unwrapped
    text (V.plain_from_fields). Raises AssertionError if the located characters do not decode to the span."""
    span = plain[span_offset:span_offset + span_len]
    if form == "plain":
        return span_offset, span_offset + span_len
    fields_order, main = V.KINDS[kind]
    f = json.loads(text) if form == "json" else __import__("yaml").safe_load(text)
    value = f[main]
    a = span_offset - V.main_field_offset(kind, f)   # offset inside the main field
    assert value[a:a + span_len] == span
    if form == "json":
        key = f"\n  {json.dumps(main)}: \""
        v0 = text.rindex(key) + len(key)
        enc = lambda s: len(json.dumps(s, ensure_ascii=False)) - 2  # noqa: E731
        s, e = v0 + enc(value[:a]), v0 + enc(value[:a + span_len])
        assert json.loads('"' + text[s:e] + '"') == span
        return s, e
    key = f"{main}: "
    v0 = len(key) if len(fields_order) == 1 else text.rindex("\n" + key) + 1 + len(key)
    if text[v0] == '"':   # double-quoted fallback (R13)
        enc = lambda s: len(V._yaml_double_quoted(s)) - 2  # noqa: E731
        s, e = v0 + 1 + enc(value[:a]), v0 + 1 + enc(value[:a + span_len])
        import yaml
        assert yaml.safe_load('k: "' + text[s:e] + '"')["k"] == span
        return s, e
    body0 = text.index("\n", v0) + 1   # after the "|2-" / "|2+" header
    s = body0 + _literal_pos(value, a)
    e = body0 + _literal_pos(value, a + span_len - 1) + 1
    first, *rest = text[s:e].split("\n")
    assert "\n".join([first, *(ln[2:] if ln else ln for ln in rest)]) == span
    return s, e


def span_token_range(offsets, start: int, end: int) -> tuple:
    """(first, last + 1) token index of tokens whose character range overlaps [start, end); offsets from a fast
    tokenizer's offset_mapping (no special tokens). (0, 0) if no token overlaps."""
    o = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    hit = np.flatnonzero((o[:, 0] < end) & (o[:, 1] > start) & (o[:, 1] > o[:, 0]))
    return (int(hit[0]), int(hit[-1]) + 1) if len(hit) else (0, 0)


# ---------- window labels (T3 as amended 2026-11-18; also T5) ----------
def window_labels(n: int, length: int, stride: int, row_label: int, span_tokens=None, half_window: bool = True) -> list:
    """Label per window of a row with n text tokens.

    One window (n <= length): the row label. Longer rows: label-0 rows give 0 for every window. Label-1 rows with a
    span (first, end) token range: 1 if the window holds at least half of the span's tokens, or (half_window=True)
    at least half of its own text tokens are span tokens; 0 if it holds none; IGNORE otherwise. Label-1 rows
    without a span (P1) return None: they are trained as a bag (multiple-instance loss on the max logit).
    """
    starts = window_starts(n, length, stride)
    if len(starts) == 1:
        return [int(row_label)]
    if int(row_label) == 0:
        return [0] * len(starts)
    if span_tokens is None:
        return None
    a, b = span_tokens
    n_span = b - a
    out = []
    for s in starts:
        w = min(length, n - s)
        held = max(0, min(b, s + w) - max(a, s))
        if held == 0:
            out.append(0)
        elif 2 * held >= n_span or (half_window and 2 * held >= w):
            out.append(1)
        else:
            out.append(IGNORE)
    return out


def encode_windows(ids: list, starts: list, length: int, cls_id: int, sep_id: int) -> list:
    """Model token ids per window: [CLS] + ids[s:s + length] + [SEP]."""
    return [[cls_id, *ids[s:s + length], sep_id] for s in starts]
