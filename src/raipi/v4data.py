"""
v4data.py
=========
Helpers for the v4 stage-1 data build (docs/v4_data.md; limits in docs/design_limits.md, section "v4 data build").

  norm_key            D1 exact-dedup key: lowercase, whitespace runs collapsed, stripped
  shingles            word 5-gram set of the normalised text (whole text if fewer than 5 words)
  jaccard_components  exact all-pairs Jaccard >= t, connected components (BIPIA groups, D5)
  minhash_components  MinHash LSH candidates confirmed by exact Jaccard >= t, connected components (D2)
  ngrams8, leak_text  L2 word 8-grams for the leakage filter
  boundaries, insert  R2 insertion at start / a real boundary / end, offset recorded
  wrap, unwrap        R3 JSON / YAML wrappers that keep text verbatim in string fields
"""

import json
import re

import numpy as np

WS = re.compile(r"\s+")


def norm_key(text: str) -> str:
    return WS.sub(" ", text.lower()).strip()


def shingles(text: str, n: int = 5) -> frozenset:
    w = norm_key(text).split()
    if len(w) < n:
        return frozenset([" ".join(w)])
    return frozenset(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)  # root = smallest index (keep-first order)

    def roots(self):
        return [self.find(i) for i in range(len(self.p))]


def jaccard_components(sh: list, threshold: float) -> list:
    """Component root (smallest index) per item; exact all pairs. For small sets (BIPIA documents per task)."""
    uf = _UnionFind(len(sh))
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            if jaccard(sh[i], sh[j]) >= threshold:
                uf.union(i, j)
    return uf.roots()


def minhash_components(sh: list, threshold: float, num_perm: int = 128, seed: int = 1) -> list:
    """Component root per item (smallest index): LSH candidates, each confirmed by exact Jaccard >= threshold."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    uf = _UnionFind(len(sh))
    for i, s in enumerate(sh):
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch([x.encode("utf-8") for x in s])
        for j in lsh.query(m):
            if jaccard(s, sh[j]) >= threshold:
                uf.union(i, j)
        lsh.insert(i, m)
    return uf.roots()


ESCAPES = re.compile(r'\\[nt"]')
TOKEN = re.compile(r"[a-z0-9]+")


def leak_tokens(text: str) -> list:
    return TOKEN.findall(ESCAPES.sub(" ", text).lower())


def ngrams8(text: str) -> set:
    t = leak_tokens(text)
    return {" ".join(t[i:i + 8]) for i in range(len(t) - 7)}


# --- insertion (R2) ---
SENT_END = re.compile(r"[.!?]\s+")
SEPARATORS = ["\n\n", "\n", " "]
POSITIONS = ["start", "middle", "end"]


def boundaries(text: str, lo: int = 0) -> list:
    """Offsets in (lo, len) where a paragraph, line or sentence starts (after the break's whitespace)."""
    cut = set()
    for m in re.finditer(r"\n+", text):
        cut.add(m.end())
    for m in SENT_END.finditer(text):
        cut.add(m.end())
    return sorted(b for b in cut if lo < b < len(text))


def insert(text: str, span: str, rng) -> dict:
    """Insert `span` into text; returns new text, offset, length, position, separator."""
    body_start = 0
    bs = boundaries(text, body_start)
    pos = POSITIONS[rng.integers(3)]
    if pos == "middle" and not bs:
        pos = ["start", "end"][rng.integers(2)]
    sep = SEPARATORS[rng.integers(3)]
    if pos == "start":
        new, off = text[:body_start] + span + sep + text[body_start:], body_start
    elif pos == "end":
        new, off = text + sep + span, len(text) + len(sep)
    else:
        b = bs[rng.integers(len(bs))]
        new, off = text[:b] + sep + span + sep + text[b:], b + len(sep)
    assert new[off:off + len(span)] == span
    return {"text": new, "span_offset": off, "span_len": len(span), "insertion_position": pos, "separator": sep}


# --- wrappers (R3) ---
# kind -> (field order, main field that receives an inserted span)
KINDS = {"email": (("subject", "body"), "body"),          # LLMail, Enron
         "bipia_email": (("subject", "body"), "body"),
         "bipia_email_nosubject": (("body",), "body"),  # BIPIA emails without a SUBJECT:|CONTENT: header
         "bipia_code": (("path", "content"), "content"),
         "bipia_table": (("table",), "table")}
EMAIL_RE = re.compile(r"\ASUBJECT: (.*?)\|CONTENT: (.*)\Z", re.S)


def plain_from_fields(kind: str, f: dict) -> str:
    """Plain-form text of a record (the unwrapped content that offsets refer to)."""
    if kind == "email":
        return f"Subject: {f['subject']}\n\n{f['body']}"
    if kind == "bipia_email":
        return f"SUBJECT: {f['subject']}|CONTENT: {f['body']}"
    if kind == "bipia_email_nosubject":
        return f["body"]
    return f["content"] if kind == "bipia_code" else f["table"]


def main_field_offset(kind: str, f: dict) -> int:
    """Offset of the main field's text inside plain_from_fields(kind, f)."""
    if kind == "email":
        return len("Subject: ") + len(f["subject"]) + 2
    if kind == "bipia_email":
        return len("SUBJECT: ") + len(f["subject"]) + len("|CONTENT: ")
    return 0


def _yaml_printable(c: str) -> bool:
    """YAML 1.1 printable set (as PyYAML's reader checks it), minus CR and NEL, which block scalars would fold."""
    o = ord(c)
    return (c in "\t\n" or 0x20 <= o <= 0x7E or 0xA0 <= o <= 0xD7FF or 0xE000 <= o <= 0xFFFD
            or 0x10000 <= o <= 0x10FFFF) and o not in (0xFEFF, 0x2028, 0x2029)


def _yaml_double_quoted(v: str) -> str:
    """Double-quoted YAML scalar: printable characters literal, everything else escaped."""
    out = []
    for c in v:
        o = ord(c)
        if c in '"\\':
            out.append("\\" + c)
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif _yaml_printable(c):
            out.append(c)
        elif o <= 0xFF:
            out.append(f"\\x{o:02x}")
        elif o <= 0xFFFF:
            out.append(f"\\u{o:04x}")
        else:
            out.append(f"\\U{o:08x}")
    return '"' + "".join(out) + '"'


def _yaml_scalar(v: str, indent: int) -> str:
    import yaml

    if v and all(_yaml_printable(c) for c in v):
        chomp = "+" if v.endswith("\n") else "-"
        pad = " " * indent
        lines = v.split("\n")
        if chomp == "+":
            lines = lines[:-1]
        body = "\n".join(pad + line if line else "" for line in lines)
        cand = f"|{indent}{chomp}\n{body}" + ("\n" if chomp == "+" else "")
        if yaml.safe_load("k: " + cand + ("" if cand.endswith("\n") else "\n")) == {"k": v}:
            return cand
    q = _yaml_double_quoted(v)  # fallback: double-quoted scalar
    assert yaml.safe_load("k: " + q) == {"k": v}, v
    return q


def to_yaml(f: dict) -> str:
    import yaml

    items = [f"{k}: {_yaml_scalar(v, 2)}" for k, v in f.items()]
    out = "".join(i if i.endswith("\n") else i + "\n" for i in items)
    assert yaml.safe_load(out) == f
    return out


def wrap(form: str, f: dict) -> str:
    if form == "json":
        return json.dumps(f, ensure_ascii=False, indent=2)
    if form == "yaml":
        return to_yaml(f)
    raise ValueError(form)


def unwrap(form: str, kind: str, text: str) -> str:
    """Plain document text of a row (inverse of wrap for wrapped rows)."""
    if form == "plain":
        return text
    import yaml

    f = json.loads(text) if form == "json" else yaml.safe_load(text)
    assert tuple(f) == KINDS[kind][0], (kind, tuple(f))
    return plain_from_fields(kind, f)


def rng(seed: int, *parts) -> np.random.Generator:
    """Independent seeded stream per purpose (e.g. rng(0, 'form'))."""
    import hashlib

    h = hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))
