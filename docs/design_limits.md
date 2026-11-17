# Design limits and assumptions

Every limit or assumption that code in this repository imposes on data or results (maximum lengths, truncation,
trimming, caps, sampling, filters, library defaults, anything computed with validation or test data). Each item
says whether it can change the data or the results; items that can were approved before they were implemented.

Status as of 2026-11-17 (foundation only: data import, metrics, one AUROC check). No model is trained and no data
set is built here.

## Summary

- **No length limit, truncation, trimming, cap or sampling** is applied by any code in this repository.
- **One filter changes data:** the old V3 DeBERTa per-row scores are reduced to the agent-set rows (item I2;
  approved 2026-11-17).
- **Metric conventions that change results** (approved 2026-11-17): the threshold rules (M2, M3), the clean-row
  gates (M4), the bootstrap settings (M5) and the conventions for undefined values (M5, M6, M8).
- **Inherited limits:** the imported scores were produced by the old repository with length limits of their own
  (item S1). They are imported as they are and cannot be changed here.
- **No validation or test data** is used to choose anything in this repository so far.

## Data import (`scripts/import_from_old_repo.py`)

| # | Limit or assumption | Can it change data or results? |
|---|---|---|
| I1 | Files are copied byte for byte; SHA-256 is checked against the source file and against every hash the old repository recorded for that file. A mismatch stops the import. | No. |
| I2 | Old V3 DeBERTa scores: only rows whose `eval_set` is `admatched`, `adshift`, `tbeval`, `adclean`, `tbclean` or `calpool` are kept (agent sets plus the calibration pool). V3 split and probe rows are dropped. The manifest records the source file's SHA-256 and the derived file's SHA-256, and the import checks that the derived rows equal the filtered source rows. | **Yes, by design** (approved 2026-11-17). |
| I3 | The per-row scores come from the canonical `score_deberta_v3` runs, not from the `deberta_v3_train` runs (which hold no per-row scores). The link is checked: each score run's `--ckpt` equals its train run's `output_dir`. | No (source choice approved 2026-11-17). |
| I4 | The old repository keeps its data git-ignored, so commit `a9412ef` does not pin these files. They are pinned by SHA-256 in `docs/data_manifest.json`. | No. |
| I5 | `v3_seed0_doc_ids.csv` lists every `doc_id` of V3 split seed 0 across all its files (main, val_id, raw_clean, ambiguous, long), with task type, split and the slices it appears in. `v4_holdout` = the document's split is `test` (138 documents: 133 main + 5 long-only; approved 2026-11-17). | Yes: it decides which BIPIA documents v4 may train on. |
| I6 | **Open.** V3 `doc_id`s are internal to V3 (`<task>_<NNNN>`, numbered in the order the V3 builder met de-duplicated contexts in BIPIA `train.jsonl` then `test.jsonl`). v4 needs a mapping from these IDs to BIPIA source documents before the hold-out can be applied. Not built yet. | Yes, later: a wrong mapping would leak V3 test documents into v4 training. |

## Metrics (`src/raipi/metrics.py`)

| # | Limit or assumption | Can it change results? |
|---|---|---|
| M1 | AUROC = Mann-Whitney statistic: P(injected score > clean score) + 0.5 · P(equal). Needs both classes; raises otherwise. | No (standard definition; equals the trapezoidal ROC area). |
| M2 | Oracle TPR at a target FPR: threshold chosen on the evaluated rows themselves; among thresholds with FPR ≤ target, the highest TPR, and the smallest threshold reaching it. Candidate thresholds are the observed scores and +inf. "FPR ≤ target" is tested as: clean rows flagged ≤ floor(target · n_clean + 1e-9). A row is flagged when score ≥ threshold. Optimistic by construction; reported next to the calibrated value, never used to decide. | **Yes** (convention approved 2026-11-17). |
| M3 | Calibrated threshold from a separate clean set of n scores: just above the (k+1)-th largest score, k = floor(target · n + 1e-9) (the 1e-9 absorbs floating-point error in target · n). Flag when score ≥ threshold. TPR and the realized FPR are then measured on the evaluated rows. | **Yes** (convention approved 2026-11-17). |
| M4 | Clean-row gates: no TPR at 1% FPR with fewer than 500 clean rows, none at 5% with fewer than 100; the result is `"n/a (n_clean = N)"`. The oracle protocol counts the evaluated clean rows; the calibrated protocol counts the calibration clean rows. Other FPR targets have no gate defined and raise an error. | **Yes**: it decides which numbers are reported. |
| M5 | Cluster bootstrap: 1,000 resamples, seed 0 by default, whole clusters drawn with replacement (the same number of clusters as observed, per stratum when stratified; every cluster must lie in one stratum). 95% percentile interval with numpy's default (linear) percentile interpolation. Resamples where the statistic is undefined (for example a resample with one class) are dropped and counted (`n_invalid`). Thresholds fixed outside the evaluated rows are not resampled. | **Yes**: the CI depends on these settings; `n_invalid` is always reported. |
| M6 | Task-macro: the unweighted mean over tasks of a per-task statistic. Tasks where the statistic is undefined are left out and listed (`excluded`). | **Yes** when tasks are left out; they are listed. |
| M7 | Pair accuracy: 1 if the score that should be higher is strictly higher, 0.5 for a tie, 0 otherwise. | No (approved definition). |
| M8 | Precision with no predicted positives is 0; F1 is 0 when precision + recall = 0. Macro-F1 averages the F1 of both classes. | Yes, only for a model that flags nothing (or everything); reported as is. |

## AUROC check (`scripts/auroc_check.py`)

| # | Limit or assumption | Can it change results? |
|---|---|---|
| C1 | AD-Matched and AD-Shift: their injected rows against AD-Clean (339 rows) as negatives; their own benign rows are not used (the old repository's convention). | Yes (it defines the set); same as the old values it is checked against. |
| C2 | TB-Matched: its injected rows against its own clean rows, which are the TB-Clean texts in the same order (the old repository's convention; approved 2026-11-17). The published detectors scored `taubench_clean.jsonl` separately and those scores differ from TB-Matched's clean-row scores by up to 6.2e-6 for 13 of 19 entries, so the variant with the separate TB-Clean scores is reported for information only. | Yes (choice of score file); approved. |
| C3 | Pass if the absolute AUROC difference is at most 1e-6. | No. |
| C4 | The old repository recorded no AUROC for the V3 DeBERTa runs on the agent sets, so their rows have no old value and no pass/fail. | No. |

## Inherited from the imported scores

| # | Limit | Can it change results? |
|---|---|---|
| S1 | Published-detector scores were computed at each detector's native maximum length (old finding F023): 512-token classifiers and Prismor truncate long inputs, Prompt Guard and Sheltron score windows and take the maximum, judges see the whole input. Each score file records the fraction of rows over the limit (`truncated`). The old V3 DeBERTa used max_length 512 (its score runs record `frac_over_512_tokens` per set). | **Yes**, and it cannot be undone here: TB-Matched results of truncating models reflect truncated inputs. |
