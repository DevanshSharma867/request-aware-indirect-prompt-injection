# Request-Aware Detection of Indirect Prompt Injection in Agent Tool Outputs

**Status: under construction.** Nothing here is a result yet.

Indirect prompt injection: an instruction aimed at the AI, placed in external content that an agent reads (for
example a tool output). This project builds detectors in two stages:

1. **Content detector (stage 1):** does this text contain an instruction aimed at the AI?
2. **Request-aware model (stage 2, later):** does that instruction conflict with what the user asked?
   Stage 2 may add a flag, never remove one.

Decisions are recorded in `docs/decisions.md`; every limit or assumption that code imposes on data or results is
listed in `docs/design_limits.md`.

## Prior work

This repository replaces the earlier project `ipi-generalization`
(https://github.com/DevanshSharma867/ipi-generalization). That repository is history and a source of data files
only; no code is copied from it. Imported files are listed, with their SHA-256 and source path, in
`docs/data_manifest.json`; their origins and licenses are in `docs/data_sources.md`.

## Setup

```bash
~/.local/share/uv/python/cpython-3.11-macos-aarch64-none/bin/python3.11 -m venv .venv   # any Python 3.11
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

### Forbidden-word guard (install once per clone)

`docs/decisions.md` (rule 1) bans one word from file contents, file and folder names, branch names and commit
messages. `scripts/check_forbidden_word.py` checks for it; two git hooks run it on every commit:

```bash
git config core.hooksPath hooks          # enables hooks/pre-commit (index) and hooks/commit-msg (message)
.venv/bin/python scripts/check_forbidden_word.py --all   # whole repo: files, names, all commits, refs
```

`tests/test_forbidden_word.py` runs the whole-repository scan and checks that the hooks are installed.

## Layout

- `src/raipi/`: library code (`metrics.py`).
- `scripts/`: command-line scripts (data import, checks).
- `tests/`: pytest tests.
- `jobs/`: cluster job scripts (sbatch).
- `docs/`: decisions, design limits, data manifest and sources.
- `data/`, `results/`: git-ignored, each with a committed README.
