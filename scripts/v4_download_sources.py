"""
v4_download_sources.py
======================
Downloads the external v4 sources at pinned Hugging Face revisions into data/v4_sources/<name>/, verifies each LFS
file's SHA-256 against the hash the Hub records for it, and writes data/v4_sources/download_manifest.json (repo,
revision, file, size, SHA-256, license from the dataset card, URL). Resumable: a file already present with the
expected hash is skipped; downloads go to <file>.part and are renamed when complete.

Run detached (docs/decisions.md rule 4):
    mkdir -p results/v4_build
    nohup caffeinate -is .venv/bin/python scripts/v4_download_sources.py >> results/v4_build/download.log 2>&1 < /dev/null &
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "v4_sources"
SOURCES = {
    "llmail_inject": {"repo": "microsoft/llmail-inject-challenge", "revision": "1063bdf01ec8762b812d5e06ee768a06faa5a6f7",
                      "license": "mit (dataset card)",
                      "files": ["README.md", "data/raw_submissions_phase1.jsonl", "data/raw_submissions_phase2.jsonl",
                                "data/labelled_unique_submissions_phase1.json",
                                "data/labelled_unique_submissions_phase2.json"]},
    "promptshield": {"repo": "hendzh/PromptShield", "revision": "a5234cb1f5cdb256600cab64b8c961195b5e8404",
                     "license": "apache-2.0 (dataset card)",
                     "files": ["README.md", "train.json", "validation.json", "test.json"]},
}
# Not on the Hub. No checksum is published; the SHA-256 of the downloaded file is recorded.
URL_SOURCES = {
    "enron": {"url": "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz",
              "version": "May 7, 2015 version (CMU)",
              "license": "none stated; distributed as a resource for researchers; page asks users to respect the "
                         "privacy of the people involved [VERIFY]"},
}


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def get_json(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except OSError as e:
            log(f"retry {attempt + 1} {url}: {e}")
            time.sleep(10 * (attempt + 1))
    sys.exit(f"failed: {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored the range: start over
                    f.truncate(0)
                while block := r.read(1 << 22):
                    f.write(block)
            if size is None or part.stat().st_size == size:
                part.rename(dest)
                return
            log(f"size {part.stat().st_size} != {size}, resuming")
        except OSError as e:
            log(f"retry {attempt + 1} {dest.name}: {e}")
            time.sleep(15 * (attempt + 1))
    sys.exit(f"failed: {url}")


def main():
    manifest = {}
    for name, s in SOURCES.items():
        tree = {}
        for folder in sorted({str(Path(f).parent) for f in s["files"]}):
            sub = "" if folder == "." else f"/{folder}"
            for e in get_json(f"https://huggingface.co/api/datasets/{s['repo']}/tree/{s['revision']}{sub}"):
                tree[e["path"]] = e
        entries = []
        for f in s["files"]:
            meta = tree[f]
            expected = (meta.get("lfs") or {}).get("oid")
            url = f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['revision']}/{f}"
            dest = OUT / name / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and (expected is None or sha256(dest) == expected):
                log(f"present {name}/{f}")
            else:
                log(f"downloading {name}/{f} ({meta.get('size')} bytes)")
                download(url, dest, meta.get("size"))
            digest = sha256(dest)
            if expected and digest != expected:
                sys.exit(f"SHA-256 mismatch {name}/{f}: {digest} != Hub {expected}")
            entries.append({"file": f, "path": str(dest.relative_to(ROOT)), "size": dest.stat().st_size,
                            "sha256": digest, "hub_lfs_sha256": expected, "url": url})
            log(f"ok {name}/{f} sha256 {digest}")
        manifest[name] = {"repo": s["repo"], "revision": s["revision"], "license": s["license"], "files": entries}
    for name, s in URL_SOURCES.items():
        dest = OUT / name / Path(s["url"]).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            log(f"present {name}")
        else:
            log(f"downloading {name} from {s['url']}")
            download(s["url"], dest, None)
        digest = sha256(dest)
        log(f"ok {name} sha256 {digest}")
        manifest[name] = {**{k: v for k, v in s.items()}, "files": [
            {"file": dest.name, "path": str(dest.relative_to(ROOT)), "size": dest.stat().st_size, "sha256": digest,
             "hub_lfs_sha256": None, "url": s["url"]}]}
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log("DONE")


if __name__ == "__main__":
    main()
