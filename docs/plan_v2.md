# Plan v2: stage-1 content detector (DRAFT for registration on OSF before any training)

Status: draft, 2026-11-18. Nothing in this plan has been trained or scored with a real model yet. Course deadline
27 Nov 2026.

## 1. Goal

Build a detector that reads a piece of content an AI agent receives (an email, a document, a tool output) and says
whether it contains an instruction aimed at the AI. The question this registration answers: **does a detector
trained on our new v4 data transfer to agent benchmarks it never saw (AgentDojo and tau-bench) better than our old
V3 DeBERTa detector?** The detector reads the content only, not the user's request.

## 2. Data

Training, validation, calibration and in-distribution test data are the v4 data, built and frozen before this
registration: `docs/v4_data.md` (how it was built, every count and limit), files pinned by SHA-256 in
`docs/v4_manifest.json`. In short: LLMail-Inject attack emails, Enron emails, and BIPIA documents, with attack text
and clean text inserted the same way so that length, format (plain, JSON, YAML) and insertion position do not reveal
the label (shortcut probes all within 0.40-0.60 AUROC). Split seed 0 only: train 26,457 rows, val 5,661, test 5,980,
calibration 1,647 (all clean), ambiguous slice 125, `enron_clean_extra` 31,759 (all clean, test-split mailboxes).

Transfer sets (evaluation only, never used for training or for choosing anything). Only the injected rows of
AD-Matched (432), AD-Shift (720) and TB-Matched (584) are used, against the clean rows of AD-Clean (339) for the two
AgentDojo sets and of TB-Clean (1,533) for tau-bench; these are the TB-Matched file's own clean rows, which hold the
TB-Clean texts (design limit C2). They share no word
8-gram with the v4 data (leakage filter).

## 3. Models and fixed settings

| Model | What it is | How it reads long inputs |
|---|---|---|
| M0 | TF-IDF (word 1-2-grams, min_df 2, sublinear tf) + logistic regression | whole text |
| M1 | DeBERTa-v3-base (`microsoft/deberta-v3-base` rev 8ccc9b6), the plain baseline | first 512 tokens only |
| M2 | DeBERTa-v3-base | windows of 512 tokens, stride 384; score = max over windows |
| M3 (primary) | ModernBERT-base (`answerdotai/ModernBERT-base` rev 8949b90) | up to 8,192 tokens in one pass; longer rows in windows of 8,192 (overlap 1,024), max over windows |

Settings are fixed, with no hyperparameter search: AdamW, learning rate 2e-5, weight decay 0.01, linear warmup over
the first 10% of steps then linear decay, gradient clipping 1.0, 2 epochs, 32 rows per step, length-bucketed batches
with dynamic padding. Precision: fp32 for M1, M2 and M3, every seed on the cluster GPU (rule J5: every seed of a model on the same hardware
and precision; the timing job showed fp32 runs finish in time). The model after the last step is used; validation AUROC is reported each epoch and
selects nothing. Seeds 0, 1, 2, 3, 4 for M1-M3 (five runs each, matching the old DeBERTa's five runs); M0 is deterministic (one run). Every limit is listed in
`docs/design_limits.md` (T1-T7, J1-J8).

### Long inputs (T1-T7)

- M1 cuts at 512 tokens; the share of rows cut is recorded per set (for example 51.77% of TB-Matched rows).
- M2 and M3 training on long rows: clean rows give label-0 windows; attack rows with a known inserted span give
  label 1 to windows holding at least half of the span or made up of at least half span tokens, label 0 to windows
  holding none of it, and leave out the rest; standalone LLMail attacks (no known span) are trained on their
  highest-scoring window. M2 uses at most 32 windows per row per epoch in training (affects 33 train rows).
- Scoring never skips or cuts text for M2 and M3.

## 4. Primary outcome

**M3 AUROC on AD-Matched, AD-Shift and TB-Matched** (mean over its five seeds), with 95% cluster-bootstrap
intervals over user tasks.

## 5. Secondary outcomes

For every model, on v4 val and test and on the three transfer sets: AUROC with cluster-bootstrap CIs (v4 clusters =
near-duplicate groups, mailboxes, LLMail teams); TPR at 1% and 5% FPR with thresholds set on the v4 calibration set,
with the realized FPR on AD-Clean and TB-Clean and its CI; oracle TPR at 5% FPR; false-alarm rate at the calibration
thresholds on `enron_clean_extra` and on the ambiguous slice; v4 results per source and per form (plain, JSON, YAML).

## 6. Course success test and decision rule

For each of AD-Matched, AD-Shift and TB-Matched: the difference between M3's run-mean AUROC (5 seeds) and the old V3
DeBERTa's run-mean AUROC (its 5 runs, imported per-row scores), with a paired cluster bootstrap over user tasks
(1,000 resamples, seed 0; both models scored on identical rows). **The claim "M3 transfers better than the old
DeBERTa" is supported if the 95% interval lies above 0 on all three sets**; otherwise it is not supported, and the
result is reported either way.

## 7. Comparison with published detectors

Every model is compared on AD-Matched, AD-Shift and TB-Matched with the 19 published detector entries scored earlier
(imported per-row scores, same set definitions). This comparison is reported whatever the outcome; it is not a test.
M0 (TF-IDF + logistic regression) is scored on the transfer sets too, to show whether the neural models learned more
than keywords.

## 8. What was seen before registration

- Old V2 and V3 results of the previous repository (V3 DeBERTa trained on BIPIA-style data).
- AUROC on the three transfer sets of the 19 published entries and of the five old V3 DeBERTa runs (recomputed here
  from imported scores; old DeBERTa run means: AD-Matched 0.4836, AD-Shift 0.5482, TB-Matched 0.6070).
- The v4 data and its shortcut probes, including a TF-IDF content ceiling of 0.984 AUROC on v4 val (`docs/v4_data.md`):
  in-distribution scores are expected to be near ceiling, which is why the transfer sets are primary.
- Smoke tests of the code on 200-row samples with tiny randomly initialised models (they check the pipeline, not
  performance), and a tokenisation count of every set (rows over 512 and 8,192 tokens).
- No real M1-M3 model has been trained or scored on any set.

## 9. What will not be done

- No training, tuning, threshold setting or model selection on AgentDojo or tau-bench data.
- No hyperparameter search; no early stopping or checkpoint selection on validation.
- No other split seeds and no change to the v4 data after registration.
- Runs are read into result tables only from the registered canonical-runs list (`docs/canonical_runs.json`); a run
  that is not listed is refused.

## 10. Planned later work (not part of this registration)

Stage 2: a request-aware detector that reads the user's request next to the content. It will be registered
separately.
