"""
check_forbidden_word.py
=======================
Fails (exit 1) if the forbidden word named in docs/decisions.md (rule 1) appears, in any capitalisation, in:

  --staged      the index: every staged path (file and folder names) and every staged file's contents
                (pre-commit hook)
  --msg FILE    a commit message file, ignoring the '#' comment lines that git strips (commit-msg hook)
  --all         the whole repository: names and contents of every tracked file and every untracked file that is
                not git-ignored, every commit message, author and committer of every commit, and every ref name
                (branches, tags)

The word is assembled from pieces below so that this file does not contain it.

    .venv/bin/python scripts/check_forbidden_word.py --all
"""

import argparse
import subprocess
import sys
from pathlib import Path

WORD = ("cl" + "au" + "de").encode()
ROOT = Path(__file__).resolve().parents[1]


def git(*args, root=ROOT) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def contains(data: bytes) -> bool:
    return WORD in data.lower()


def line_hits(where: str, data: bytes) -> list[str]:
    """'where:line' for every line of `data` that contains the word (case-insensitive)."""
    return [f"{where}:{i}" for i, line in enumerate(data.splitlines(), 1) if contains(line)]


def name_hits(path: str) -> list[str]:
    """The path itself if any of its components (folder or file name) contains the word."""
    return [f"name: {path}"] if contains(path.encode()) else []


def scan_staged(root=ROOT) -> list[str]:
    hits = []
    for entry in git("ls-files", "--cached", "--stage", "-z", root=root).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        sha, p = meta.split()[1].decode(), path.decode()
        hits += name_hits(p)
        hits += line_hits(f"staged {p}", git("cat-file", "blob", sha, root=root))
    return hits


def scan_message(text: bytes, where: str = "commit message") -> list[str]:
    kept = b"\n".join(line for line in text.splitlines() if not line.lstrip().startswith(b"#"))
    return line_hits(where, kept)


def scan_all(root=ROOT) -> tuple[list[str], dict]:
    hits, counts = [], {"files": 0, "commits": 0, "refs": 0}
    for p in git("ls-files", "--cached", "--others", "--exclude-standard", "-z", root=root).decode().split("\0"):
        if not p:
            continue
        hits += name_hits(p)
        f = Path(root) / p
        if f.is_file():
            hits += line_hits(p, f.read_bytes())
        counts["files"] += 1
    if _has_head(root):
        log = git("log", "--all", "--format=%H%x00%an <%ae>%x00%cn <%ce>%x00%B%x00%x01", root=root)
        for rec in log.split(b"\x01"):
            parts = rec.strip(b"\n").split(b"\0")
            if len(parts) < 4:
                continue
            sha = parts[0].decode()[:12]
            hits += line_hits(f"commit {sha} identity", parts[1] + b"\n" + parts[2])
            hits += line_hits(f"commit {sha} message", parts[3])
            counts["commits"] += 1
    for ref in git("for-each-ref", "--format=%(refname)", root=root).decode().split():
        hits += [f"ref: {ref}"] if contains(ref.encode()) else []
        counts["refs"] += 1
    return hits, counts


def _has_head(root) -> bool:
    return subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=root,
                          capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--staged", action="store_true")
    g.add_argument("--msg", type=Path)
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()
    counts = {}
    if a.staged:
        hits = scan_staged()
    elif a.msg:
        hits = scan_message(a.msg.read_bytes())
    else:
        hits, counts = scan_all()
    if hits:
        print("forbidden word found (docs/decisions.md, rule 1):")
        print("\n".join(f"  {h}" for h in hits))
        sys.exit(1)
    scope = "staged files" if a.staged else "commit message" if a.msg else (
        f"{counts['files']} files, {counts['commits']} commits, {counts['refs']} refs")
    print(f"forbidden-word check passed ({scope})")


if __name__ == "__main__":
    main()
