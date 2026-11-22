# results/

Everything in this folder except this README is git-ignored. Each script that writes here says so in its
docstring. Results are regenerated from committed scripts and the data in `data/` (see `data/MANIFEST.json`).

- `auroc_check.json`: `scripts/auroc_check.py`, the correctness check of `src/raipi/metrics.py` against the
  AUROC values recorded in the old repository.
- `analysis/`: `scripts/analysis/` (classification metrics, head-to-head bootstrap, error analysis, tau-bench check,
  `summary.md`). Added after plan v2, not in the registered plan. Run `classification.py`, `headtohead.py`,
  `errors.py`, `tb_check.py`, then `summary.py` (plotting needs matplotlib). Report additions: `dataset_stats.py`,
  `model_details.py`, `length_errors.py`, `figures.py`, then `summary_additions.py` (`summary_additions.md`).
