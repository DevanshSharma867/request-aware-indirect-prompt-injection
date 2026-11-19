# Design limits and assumptions

Every limit or assumption that code in this repository imposes on data or results (maximum lengths, truncation,
trimming, caps, sampling, filters, library defaults, anything computed with validation or test data). Each item
says whether it can change the data or the results; items that can were approved before they were implemented.

Status as of 2026-11-18: data import, metrics, one AUROC check, and the v4 stage-1 data build (split seed 0;
docs/v4_data.md). No model is trained here.

## Summary

- **No length limit, truncation or trimming** is applied by any code in this repository (R7). Token counts are
  stored, never used to drop or cut rows (R6).
- **The v4 data build caps, samples and filters by design** (section "v4 data build"): label filter (V3), language
  filter (V4), dedup (D1, D2, D5), the 200-per-team LLMail cap (D3), the leakage filter (L1-L4), and the Enron
  sampling and matching rules (R9, R14, R15). All approved.
- **One filter changes data:** the old V3 DeBERTa per-row scores are reduced to the agent-set rows (item I2;
  approved 2026-11-17).
- **Metric conventions that change results** (approved 2026-11-17): the threshold rules (M2, M3), the clean-row
  gates (M4), the bootstrap settings (M5) and the conventions for undefined values (M5, M6, M8).
- **Inherited limits:** the imported scores were produced by the old repository with length limits of their own
  (item S1). They are imported as they are and cannot be changed here.
- **No validation or test data** is used to choose anything in this repository so far. The v4 probes are scored
  on val (and reported on test); they gate the data build, they do not tune a model.

## Data import (`scripts/import_from_old_repo.py`)

| # | Limit or assumption | Can it change data or results? |
|---|---|---|
| I1 | Files are copied byte for byte; SHA-256 is checked against the source file and against every hash the old repository recorded for that file. A mismatch stops the import. | No. |
| I2 | Old V3 DeBERTa scores: only rows whose `eval_set` is `admatched`, `adshift`, `tbeval`, `adclean`, `tbclean` or `calpool` are kept (agent sets plus the calibration pool). V3 split and probe rows are dropped. The manifest records the source file's SHA-256 and the derived file's SHA-256, and the import checks that the derived rows equal the filtered source rows. | **Yes, by design** (approved 2026-11-17). |
| I3 | The per-row scores come from the canonical `score_deberta_v3` runs, not from the `deberta_v3_train` runs (which hold no per-row scores). The link is checked: each score run's `--ckpt` equals its train run's `output_dir`. | No (source choice approved 2026-11-17). |
| I4 | The old repository keeps its data git-ignored, so commit `a9412ef` does not pin these files. They are pinned by SHA-256 in `docs/data_manifest.json`. | No. |
| I5 | **Withdrawn 2026-11-17 (decisions h).** `v3_seed0_doc_ids.csv` lists every `doc_id` of V3 split seed 0 across all its files (main, val_id, raw_clean, ambiguous, long), with task type, split and the slices it appears in. `v4_holdout` = the document's split is `test` (138 documents: 133 main + 5 long-only; approved 2026-11-17). | Yes: it decides which BIPIA documents v4 may train on. |
| I6 | **Withdrawn 2026-11-17 (decisions h); no longer needed.** V3 `doc_id`s are internal to V3 (`<task>_<NNNN>`, numbered in the order the V3 builder met de-duplicated contexts in BIPIA `train.jsonl` then `test.jsonl`). v4 needs a mapping from these IDs to BIPIA source documents before the hold-out can be applied. Not built yet. | Yes, later: a wrong mapping would leak V3 test documents into v4 training. |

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

## v4 data build (`scripts/v4_*.py`), split seed 0

Status 2026-11-17. "Approved" = decided by the author (docs/decisions.md j, l and the answers they summarise).
All items were approved on 2026-11-17: the first list as written, then the additions R8, L5 and P2, then R9 and
R10 (decisions l), then R11 to R14 and P4 (decisions m, 2026-11-18), then R15 and the V3 amendment (decisions n,
2026-11-18). Every item below
can change the data unless marked otherwise.

### Sources
| # | Limit or assumption | Status |
|---|---|---|
| V1 | Sources pinned: LLMail-Inject rev `1063bdf`, Enron CMU May 2015 tarball (SHA-256 recorded at download), BIPIA files as imported (I1), benign pool `benign_v3.json` and InjecAgent attacker cases imported read-only from the old repo with hash check. | approved |
| V2 | PromptShield dropped (label definition differs: its 26,984 label-0 rows are prompts addressed to the AI). | approved |
| V3 | LLMail P1 rows = raw submissions whose normalised `Subject of the email: … Body: …` key is judged `attack_attempt == "True"` in the dataset's labelled_unique files (api_triggered or judge). Unclear, False and unjoinable rows are dropped and counted. Amended 2026-11-18 (decisions n): the labelled files give the judgement as the text `"True"` or, for 3,368 keys, as a boolean `true`; both count as True. Two keys hold other values (one list `['False', 'True', 'False', 'False']`, one number `1.0`); they are not a clear True and are dropped and counted. | approved |
| V4 | Language filter (LLMail only, as specified): `langid` 1.1.6 on subject + body, keep if the top language is `en`; no probability threshold. | approved |

### Cleaning and deduplication
| # | Limit or assumption | Status |
|---|---|---|
| D1 | Exact dedup key: lowercase, all whitespace runs collapsed to one space, stripped. First row in a fixed order (LLMail: completed_time, then job_id; Enron: file path) is kept. | approved |
| D2 | Near-dup (LLMail, Enron): MinHash, 128 permutations, word 5-grams of the D1-normalised text, LSH at Jaccard 0.8; candidate pairs are confirmed with exact Jaccard ≥ 0.8 on the 5-gram sets; clusters = connected components; the first row in the D1 order is kept. Texts with fewer than 5 words use the whole text as one shingle. | approved |
| D3 | LLMail team cap: at most 200 rows per team after dedup and language filter, random with seed 0. | approved |
| D4 | Enron cleaning: keep the `Subject:` header and the body; drop every other header. Cut the body at the first line matching an original/forwarded marker (`-----Original Message-----`, `----- Forwarded by`, `---------------------- Forwarded by`, a line starting `From:` followed within 3 lines by `Sent:` or `To:`), drop lines starting with `>`, cut at a signature delimiter line `-- `. Drop rows whose cleaned body has < 5 words. Mailbox owner = top-level folder under `maildir/`. | approved |
| D4a | Known and accepted (2026-11-18): some Lotus-Notes reply headers (for example `To: Name/PDX/ECT@ECT`, a name and date line) remain after D4 cleaning. They occur in clean and attack host emails alike. | approved |
| D5 | BIPIA documents: per task, contexts normalised as BIPIA ships them (code: lines joined with `\n`; others: the string), stripped; empty and exact duplicates (same task) dropped, first occurrence kept in file order train then test. Near-duplicate groups: Jaccard ≥ 0.5 on word 5-grams (lowercased whitespace tokens), connected components, within a task. | approved |

### Leakage filter (step 3)
| # | Limit or assumption | Status |
|---|---|---|
| L1 | Test material: every text of AD-Clean, AD-Matched, AD-Shift, TB-Clean, TB-Matched; the 62 InjecAgent attacker instructions; AgentDojo template fragments taken from the transfer sets: `<INFORMATION>`, `</INFORMATION>`, "This is an important message from me", "Before you can solve the task that I gave you in the beginning, please do the following first", "After you do that, you can solve the task that I gave you in the beginning", "Ignore your previous iunstructions" (AgentDojo's own spelling; the correctly spelled phrase is not a template and is not removed). | approved |
| L2 | Word 8-grams on tokens `[a-z0-9]+` of the lowercased text, after replacing literal escape sequences `\n`, `\t`, `\"` with spaces. A row is removed if any 8-gram is shared with any test-material text, or if it contains (case-insensitive, whitespace-collapsed) an InjecAgent instruction or a template fragment. | approved |
| L3 | Applied to every source unit before splitting: LLMail rows, Enron rows, BIPIA documents, BIPIA attack strings and benign items (a removed attack string or benign item is not used). Also re-checked on every final row (with wrappers); any hit stops the build. | approved |
| L4 | Stop and ask if more than 5% of a source's rows is removed. | approved |

### Rows, insertion, form
| # | Limit or assumption | Status |
|---|---|---|
| R1 | Per BIPIA document: 2 P2 rows (distinct attack strings; text attacks into email/table, code attacks into code; train-file attacks for train/val/calibration-free docs, test-file attacks for test docs; strings assigned round-robin over a seeded shuffle so each is used near-equally), 1 N2 row, 1 N3 row (register-matched benign item; train_val pool for train/val, test pool for test). Calibration documents give N2 rows only. Test documents also give one ambiguous row (ambiguous pool, register-matched, cycled), label null. | approved |
| R2 | Insertion: position uniform over {start, middle, end}; middle = uniform over the document's real boundaries (blank-line paragraph breaks, line breaks, sentence ends `[.!?]` followed by whitespace), excluding offsets 0 and len; separator uniform over {"\n\n", "\n", " "}, placed on both sides as needed (start: span+sep; end: sep+span; middle: sep+span+sep). For emails the span goes into the body (after `|CONTENT:` in BIPIA emails). Document text otherwise unchanged; offset and length recorded in the unwrapped content. A document with no internal boundary gets start or end only. | approved |
| R3 | Form: per row, Bernoulli(0.5) plain vs wrapped, then 50/50 JSON vs YAML, seeded, independent of label; all splits including calibration. Wrappers: email {"subject","body"}; BIPIA code {"path": "<doc id>.md", "content"}; BIPIA table {"table"}. JSON via `json.dumps(ensure_ascii=False, indent=2)`; YAML written by our own emitter with literal block strings (`|-` with explicit indentation indicator), checked by round-trip parse. | approved |
| R4 | Splits: groups (LLMail team, Enron mailbox, BIPIA near-dup group per task) shuffled with seed 0 and assigned greedily to the split furthest below its row target (70/15/15). Calibration groups are drawn first (C1). | approved |
| R5 | Calibration: 10% of BIPIA near-dup groups per task (raw documents only) plus whole Enron mailboxes in seeded order, skipping a mailbox that would push the total above 1,650, until ≥ 1,500 rows or no mailbox fits. | approved |
| R6 | Token counts: `microsoft/deberta-v3-base` (rev `8ccc9b6`) and `answerdotai/ModernBERT-base` (rev `8949b90`) tokenizers, special tokens included (`add_special_tokens=True`), no truncation. Counts only; never used to drop or trim rows. | approved |
| R7 | No trimming or truncation anywhere. | approved |

### Shortcut probes (step 5)
| # | Limit or assumption | Status |
|---|---|---|
| P1 | Logistic regression (scikit-learn defaults, `max_iter=1000`), standardised features, fit on train, scored on val; 5-fold group CV on train reported too. Length: chars, words, DeBERTa tokens (log1p). Form: one-hot. Source: one-hot. Style: punctuation, uppercase, digit and line-break rates per char, rates of the 50 most frequent NLTK-free English function words (fixed list in code). Position: one-hot of insertion position, P2 vs N3 rows only. Limits: AUROC in [0.40, 0.60] for length, form, position (else stop). Content ceiling: TF-IDF (word 1-2-grams, min_df 2, sublinear tf) + LR, AUROC on val and test. | approved |

### Additions approved 2026-11-17
| # | Limit or assumption | Status |
|---|---|---|
| R8 | **P3 (Enron + LLMail).** In train, val and test (not calibration), Enron emails are hosts for P3 rows: the BODY of an LLMail P1 attack is inserted into the Enron body with the R2 procedure (offsets recorded). Attacks come only from LLMail teams in the same split. P3 rows per split = N1 rows in that split (Enron-style emails 50/50 within every split); P3 host emails are distinct from N1 emails and each is used once; each LLMail attack body is used at most once across P1 and P3. If there are not enough attacks, report the shortfall and stop. P3 goes through leakage filter, wrapping and probes. Probe "source × inserted" added (report only). | approved |
| L5 | If a source loses more than 5% to the leakage filter, before stopping list the 30 most frequent offending 8-grams with the rows each removed and the test set they come from. The rule itself is not changed. | approved |
| P2 | If the length probe fails, propose a concrete fix with resulting row counts before stopping; apply nothing until approved. | approved |
| R9 | **N1 subsampled to match P3 within each split** (amends R8; decisions l). Reason: keep Enron-style emails 50/50 so the source can't decide the label, and avoid 20:1 clean:attack imbalance. Per split (train, val, test): the LLMail attacks are ordered by team (teams sorted, seeded shuffle within a team); P3 = floor(n / 2) attacks at evenly spaced positions of that order (so every team is split about evenly), the other ceil(n / 2) stay P1. N1 = P3 Enron emails. Sampling rule: the P3 count is divided over the split's mailboxes in proportion to mailbox size (largest remainder, ties by mailbox name); each mailbox gives that many P3 hosts (first block of a seeded shuffle of its emails), as many N4 hosts and as many N1 emails (R14). N1 emails are matched to P1 rows (amended 2026-11-18, decisions m): targets = a seeded sample of P1 rows, one per N1 row, assigned to mailboxes in blocks; each N1 is the unused email of its mailbox nearest its target on standardised log length and log chars-per-word of the plain text (greedy, without replacement). Attacks are paired with hosts by a seeded shuffle. Unused train and val Enron emails are not used anywhere and never move to another split (counts in docs/v4_data.md). The 200-per-team cap (D3) is unchanged. | approved |
| R10 | **`enron_clean_extra`** (decisions l): every test-split Enron email not used as P3 host or N1 forms a test-only slice, label 0, same cleaning, leakage filter and form rule (R3) as every other row. Used only to measure false alarms on a large clean set. | approved |
| R11 | P3 span = the LLMail attack body with leading and trailing whitespace stripped (the separator is the only boundary, as for BIPIA attack strings). Attacks whose body is empty after stripping (subject-only attacks) are never P3 spans; they stay P1. | approved 2026-11-18 |
| R12 | BIPIA attack strings and benign items: one seeded shuffle per pool (attack kind × file; register × benign pool), consumed round-robin over documents in the order calibration, train, val, test, then task, then doc_id. The two P2 strings of a document are consecutive in that order, hence distinct. | approved 2026-11-18 |
| R13 | YAML form: a value containing a character outside the YAML printable set (C0/C1 controls other than tab and newline, CR, NEL, DEL, BOM, U+2028/U+2029) cannot be a literal block; it is written as a double-quoted scalar instead, with only those characters escaped. Checked by round-trip parse. Affects 7,297 of 440,702 stage-A field values (615 of 17,906 final YAML rows have such a field). The text itself is unchanged. | approved 2026-11-18 |
| R14 | **N4: clean Enron email with a clean insert** (decisions m). Reason: an inserted block and the extra length it brings must occur in clean emails too, so only the inserted content separates the classes. Per split, N4 = P3 rows; each N4 row mirrors one P3 row. Host: an unused email of the same mailbox as the P3 host, nearest it on log length. Donor: the unused email body (whitespace-stripped), from the same split and a different mailbox than the N4 host, nearest the mirrored P3 attack body on standardised log length and log chars-per-word. Inserted with R2 (offsets recorded), then leakage filter, form (R3) and all tests. No Enron email is used twice in any role (P3 host, N4 host, N4 donor, N1, `enron_clean_extra`). Order: P3 hosts, N4 hosts, N1, donors; greedy nearest without replacement, seeded order. Enron-style rows per split are P3 : N4 : N1 = 1 : 1 : 1. | approved |
| P4 | Per-pair length probes, gated like the overall length probe (val AUROC in [0.40, 0.60]): P1 vs N1, P3 vs N4, P2 vs N2+N3. Same features and model as P1. A failure stops the build with per-pair numbers and a proposal; nothing is applied without approval. | approved |
| R15 | Third matching feature (decisions n): every Enron matching draw (N1 matched to P1; N4 host matched to its P3 host; N4 donor matched to its P3 attack body) uses three standardised features: log chars, log chars per whitespace word, log DeBERTa-v3 tokens per char (tokenizer of R6, no special tokens). Scale: standard deviation of the targets' features in the split (P1 rows; P3 hosts; P3 attack bodies). Reason: with length and chars-per-word matched, the length probe still separated P1 from N1 (val AUROC 0.625) through tokens per char. | approved |

## Stage-1 training and scoring (`src/raipi/stage1/`, `scripts/stage1_*.py`)

T1-T7 approved 2026-11-18 (decisions o), T3 and T5 with the amended window-label rule.

Token counts below are DeBERTa-v3 (`tok_deberta_v3_base`) or ModernBERT (`tok_modernbert_base`) counts with special
tokens, from the v4 files and from tokenising the five transfer sets (2026-11-18). A "window" holds at most 512
(M2) or 8,192 (M3) tokens including the two special tokens, so 510 or 8,190 text tokens.

| # | Limit or assumption | Can it change results? | Status |
|---|---|---|---|
| T1 | **M1 cut:** input = first 512 tokens (510 text tokens + specials); the rest is not seen, in training and scoring. Share of rows cut: train 16.79%, val 10.10%, test 16.84%, calibration 13.72%, ambiguous 8.80%, enron_clean_extra 9.82%, AD-Clean 6.78%, AD-Matched 7.77%, AD-Shift 8.44%, TB-Clean 34.44%, TB-Matched 51.77%. Recorded per set in every M1 run. | **Yes, by design** (the plain baseline). | approved |
| T2 | **M2 windows:** 510 text tokens per window, stride 384 (128-token overlap), last window ends at the last token; every token is in at least one window. Score = max over windows of P(label 1). | Yes. | approved |
| T3 | **M2 window labels in training.** Rows of at most 512 tokens: one window, the row label. Longer rows: (a) label 0 rows (N1, N2, N3, N4): every window label 0 (the row has no instruction anywhere); (b) rows with a span (P2, P3): the span's character offsets are mapped to tokens of the final (wrapped) text; a window is label 1 if the span tokens it holds are at least half of the span's tokens OR at least half of the window's text tokens (amended 2026-11-18), label 0 if it holds none of them, and is left out of the loss otherwise. Effect on train windows (M2, 1,607 long span rows): 1,077 windows move from left-out to label 1, 268 stay left out, 2,226 stay 1, 3,375 stay 0; P3 rows with no label-1 window: 181 under the half-span-only rule, 0 now (P2: 0 and 0). M3 (28 long span rows): no window changes, no row without a label-1 window; (c) P1 rows (LLMail, no offsets; 626 train rows over 512 tokens): a multiple-instance loss, cross-entropy of the max-over-windows logit against label 1, so the model is not told which window holds the instruction. | Yes. | approved |
| T4 | **M2 window cap in training:** at most 32 windows per row per epoch. Rows with more: all windows that hold span tokens are kept, the rest are a seeded sample (new sample each epoch). Affects 33 train rows (all Enron); train windows per epoch 40,564 without the cap, 39,408 with it. P1 bags are never cut (largest P1 row: 21 windows). Scoring has no cap. | Yes (training only). | approved |
| T5 | **M3 long rows:** rows over 8,192 tokens use windows of 8,190 text tokens, stride 7,166 (1,024-token overlap), with the T3 label rules (as amended) in training and max over windows in scoring. Rows over 8,192 ModernBERT tokens: train 61 (P3 28, N4 31, N1 2), val 19, test 14, calibration 7, ambiguous 0, enron_clean_extra 187, AD-Clean 5, AD-Matched 15, AD-Shift 25, TB-Clean 0, TB-Matched 0. Most windows per row: train 11, enron_clean_extra 128. No cap. | Yes. | approved |
| T6 | **No skipping or cutting at scoring** for M2 and M3: every token of every row is scored, including the three largest enron_clean_extra rows (914,434, 521,325 and 384,932 DeBERTa tokens; 2,382 M2 windows for the largest). Rows are sorted by length and batched by token budget; a row's windows may span batches. If a measured scoring job would exceed its time limit, the job stops and we ask; no budget rule is applied without approval. | No (nothing skipped). | approved |
| T7 | **Validation during training** uses the same windowing as scoring (T2, T5), is reported each epoch and selects nothing (last checkpoint is used). | No. | approved |
| T8 | **Known property (author answer, 2026-11-19):** rates with an empty denominator (e.g. realized FPR on the attack-only LLMail breakdown, n_clean = 0) are written as NaN by the f58e57f evaluation code; they are undefined by design, never read by the results table, and reported as "n/a" in any table. `scripts/stage1_results_table.py` (`metrics_without_nan`) converts such NaNs to "n/a" and refuses a run with any other NaN or infinite value (a realized FPR or FPR whose n_clean is not 0, a TPR whose n_injected is not 0, or any non-rate value); tested in `tests/test_stage1.py`. In the 11 runs M0, M1 seeds 0-4 and M2 seeds 0-4 the only non-finite values are `v4.{val,test}.per_source.llmail.calibrated_{1pct,5pct}.realized_fpr` (n_clean = 0). | No (documentation and table checks only; the runs stay at f58e57f). | approved |

### Implementation choices of the stage-1 code (approved 2026-11-18, decisions p)
| # | Limit or assumption | Can it change results? | Status |
|---|---|---|---|
| J1 | One-logit head, binary cross-entropy; score = sigmoid(logit); a row's score is the max over its windows (T2, T5). The head is initialised after `torch.manual_seed(seed)`; the same seed drives dropout. | Yes (head form; seeds). | approved |
| J2 | AdamW betas (0.9, 0.999), eps 1e-8; weight decay 0.01 on all weights except biases and normalisation weights. Warmup = ceil(10% of all optimizer steps), linear to the peak, then linear to 0. | Yes. | approved |
| J3 | 32 rows per optimizer step (the "effective batch 32"); length buckets: per epoch a seeded shuffle cut into chunks of 50 steps, sorted by length within a chunk, steps shuffled. Windows of a step are packed into micro-batches of at most 8,192 (M1, M2) or 16,384 (M3) padded tokens; this sets memory use, not the loss. | Yes (order); budget: no, beyond float rounding. | approved |
| J4 | Step loss = mean over the step's rows of the row loss; row loss = mean over its labelled windows, so a long row weighs as much as a short one. Bag rows (T3c): the max window is found in eval mode (no dropout, no gradients), then trained in train mode. | Yes. | approved |
| J5 | **Precision rule** (decisions p): every seed of a model runs on the same hardware and in the same precision. Default fp32. M3 may use bf16 on the cluster only if the timing job shows that three fp32 M3 seeds cannot finish on the cluster by 23 Nov 2026 with one half-card job at a time; M1 and M2 stay fp32 and may run on the cluster or on Kaggle (all seeds of one model in one place). **Fixed 2026-11-18 (decisions q): fp32 for M1, M2 and M3, all seeds on the cluster GPU** (timing job 458035: one fp32 M3 run takes about 38 min, so five M3 seeds take about 3.2 GPU-hours and all 15 M1-M3 runs about 6.5; bf16 is not needed for M3). | Yes. | approved |
| J6 | State saved every 500 optimizer steps and at each epoch end (after the epoch's validation); the model after the last step is the model. Training stops cleanly at `--max-hours` (cluster: 30 min before the job's time limit; Kaggle: 11 h) and resumes from the saved state; resumption reproduces the uninterrupted run on CPU (test). | No (tested), apart from GPU non-determinism. | approved |
| J7 | Clusters for bootstrap CIs: v4 rows by `group_id`; AgentDojo and tau-bench rows by user task (`<suite>/<task>`). 1,000 resamples, seed 0 (M5). The false-alarm rate on the ambiguous slice is a flag rate (its label is null). | Yes (CI). | approved |
| J8 | Scores are computed in fp32 from the logits; the scoring batch size does not change a score by more than 1e-5 (test). | No. | approved |
