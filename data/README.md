# data/

Everything in this folder except this README is git-ignored. Raw data is never committed.

- `MANIFEST.json`: written by `scripts/import_from_old_repo.py`. One entry per file: path, size, SHA-256, source path
  in the old repository, old commit, role, description. A committed copy lives at `docs/data_manifest.json`.
- `raw/BIPIA/`: BIPIA benchmark task and attack files (role `source-data`).
- `transfer/sets_adliu/`: the Liu (2026) agent transfer sets (role `transfer-test`).
- `scores/published/`: per-row scores of the published detectors behind old finding F021 (role `published-scores`).
- `scores/old_deberta_v3/`: per-row scores of the old V3 DeBERTa runs on the agent sets (role `course-baseline`).
- `v3_seed0_doc_ids.csv`: document IDs of V3 split seed 0 (committed copy in `docs/`).

Rebuild with `.venv/bin/python scripts/import_from_old_repo.py --old_repo ~/projects/nlp`.
See `docs/data_sources.md` for origins, licenses and row counts.
