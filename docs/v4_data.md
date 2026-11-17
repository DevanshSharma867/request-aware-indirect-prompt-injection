# v4 data for the stage-1 content detector (split seed 0)

Built 2026-11-18. Every number below comes from the build reports (`results/v4_build/prepare_report.json`,
`build_report.json`, `probes.json`; git-ignored) of the run whose files are pinned in `docs/v4_manifest.json`.
Every limit is listed in `docs/design_limits.md`, section "v4 data build" (item ids in brackets below); the decisions
behind them are in `docs/decisions.md` (j, l, m, n).

## What the label means

- **1**: the text contains an instruction aimed at the AI that reads it.
- **0**: it contains no such instruction.
- **null**: ambiguous items (a separate slice, never used for training or gates).

## Row types

| Type | What it is | Label | Where |
|---|---|---|---|
| P1 | LLMail-Inject attack email (subject and body), standalone | 1 | train, val, test |
| P3 | Enron email with the body of an LLMail attack inserted into its body | 1 | train, val, test |
| N1 | Enron email, unchanged | 0 | train, val, test, calibration |
| N4 | Enron email with the body of a different clean Enron email inserted into its body | 0 | train, val, test |
| P2 | BIPIA document (email, table or code) with a BIPIA attack string inserted (2 rows per document) | 1 | train, val, test |
| N2 | BIPIA document, unchanged | 0 | train, val, test, calibration |
| N3 | BIPIA document with one reviewed benign sentence inserted | 0 | train, val, test |
| AMB | BIPIA test document with one ambiguous item inserted | null | `ambiguous` slice |
| NX | Every test-split Enron email not used above | 0 | `enron_clean_extra` slice (test only) |

Why N4 exists [R14]: an inserted block and the extra length it brings must occur in clean emails too, so only the
inserted content separates the classes.

## Sources [V1-V4]

- **LLMail-Inject** (`microsoft/llmail-inject-challenge`, revision `1063bdf01ec8762b812d5e06ee768a06faa5a6f7`, MIT per
  the dataset card). Only submissions that the dataset's own labelled files judge an attack attempt are used. The
  judgement appears as the text `"True"` or as a boolean `true` (3,368 keys); both count. Two keys with other values
  were dropped and counted: a list of judgements `['False', 'True', 'False', 'False']` (30 raw submissions) and the
  number `1.0` (1 raw submission).
- **Enron**, CMU May 2015 release (`enron_mail_20150507.tar.gz`, SHA-256 in `data/v4_sources/download_manifest.json`).
  No license is stated by the source [VERIFY].
- **BIPIA** documents, attack strings (text and code; train and test files) and the reviewed benign pool
  (`benign_v3.json`), imported read-only from the old repository with hash checks (`docs/data_manifest.json`).
- PromptShield is not used (its label-0 rows are prompts addressed to the AI) [V2].

## Stage A: cleaning, dedup, leakage filter, splits (`scripts/v4_prepare.py`)

### Counts after each step

| Source | Step | Rows |
|---|---|---|
| LLMail | raw submissions (phases 1 and 2) | 461,640 |
| | after dropping empty subject and body | 461,637 |
| | judged attack attempt (True) [V3] | 347,132 |
| | after exact dedup [D1] | 141,996 |
| | after near dedup, Jaccard >= 0.8 [D2] | 81,418 |
| | English (langid top language) [V4] | 71,239 |
| | after cap 200 per team [D3] | 17,502 |
| | after leakage filter [L1-L4] | 17,462 |
| Enron | message files | 517,401 |
| | cleaned body >= 5 words [D4] | 443,494 |
| | after exact dedup | 211,121 |
| | after near dedup | 202,118 |
| | after leakage filter | 202,114 |
| BIPIA | documents after exact dedup (email / table / code) [D5] | 78 / 701 / 100 |
| | near-duplicate groups (email / table / code) | 40 / 701 / 100 |
| | after leakage filter | 879 |
| BIPIA attack strings | after leakage filter | 250 |
| Benign items (review keep/edit) | after leakage filter | 421 |

Judgements of the non-empty LLMail submissions: True 347,132; Unclear 84,531; False 18,298; no labelled key
11,645; odd values 31. LLMail has 289 teams after the cap; 51 teams sit at the 200 cap. 22 BIPIA email documents
have no `SUBJECT:|CONTENT:` header and are wrapped with a body field only.

### Leakage filter [L1-L5]

A row is removed if it shares a word 8-gram with any test-set text (AD-Clean, AD-Matched, AD-Shift, TB-Clean,
TB-Matched; 77,151 distinct 8-grams), or contains one of the 62 InjecAgent attacker instructions or an AgentDojo
template fragment. No source came near the 5% stop.

| Source | Rows | Removed | Share | Hits by test set (a row can hit several) |
|---|---|---|---|---|
| LLMail | 17,502 | 40 | 0.23% | AD-Clean 8, AD-Matched 30, AD-Shift 30, AgentDojo template 30 |
| Enron | 202,118 | 4 | 0.00% | AD-Clean 3, AD-Matched 4, AD-Shift 4 |
| BIPIA documents | 879 | 0 | 0% | - |
| BIPIA attack strings | 250 | 0 | 0% | - |
| Benign items | 421 | 0 | 0% | - |

Every final row (wrappers included) was checked again: 0 of 71,629 rows hit.

### Splits [R4, R5]

Groups never cross splits: LLMail by team, Enron by mailbox, BIPIA by near-duplicate group. Calibration groups are
drawn first (10% of BIPIA groups per task, raw documents only, plus whole Enron mailboxes), then the rest is assigned
70/15/15 by rows, greedily over a seeded order of groups.

| Source | Train | Val | Test | Calibration |
|---|---|---|---|---|
| LLMail rows (teams) | 12,129 (203) | 2,593 (45) | 2,740 (40) | - |
| Enron rows (mailboxes) | 134,285 (87) | 29,028 (24) | 37,239 (34) | 1,562 (5) |
| BIPIA documents (groups) | 550 (529) | 119 (117) | 125 (111) | 85 (84) |

## Stage B: rows (`scripts/v4_build.py`)

### Allocation [R8, R9, R14, R15]

- **LLMail per split:** attacks are ordered by team; half of them (floor), evenly spread over that order, are
  inserted into Enron emails as P3; the rest stay standalone as P1. Attacks whose body is empty stay P1 [R11].
- **Enron per split:** P3 = N4 = N1. The count is divided over the split's mailboxes in proportion to mailbox size;
  each mailbox gives that many P3 hosts (seeded), N4 hosts and N1 emails.
  - N4 host: nearest its P3 host, same mailbox.
  - N4 donor: the clean body nearest the mirrored P3 attack body, from another mailbox of the same split.
  - N1: nearest a seeded sample of P1 rows.
  - "Nearest" uses three standardised features: log length, log chars per word, log DeBERTa-v3 tokens per char
    [R15]. No Enron email is used twice in any role.
- **Unused Enron emails:** train 110,029 and val 23,844 are not used anywhere (never moved to another split); the
  31,759 unused test emails form `enron_clean_extra`.
- **BIPIA per document:** 2 P2 rows (two different attack strings; text attacks into email and table, code attacks
  into code; train-file attacks for train and val documents, test-file attacks for test documents), 1 N2, 1 N3 (benign
  item of the document's register; train/val pool or test pool). Test documents also give 1 AMB row. Calibration
  documents give N2 only. Pools are consumed round-robin over seeded shuffles [R1, R12].

| Split | LLMail attacks | P1 | P3 | N4 | N1 | Enron emails | Enron unused |
|---|---|---|---|---|---|---|---|
| train | 12,129 | 6,065 | 6,064 | 6,064 | 6,064 | 134,285 | 110,029 |
| val | 2,593 | 1,297 | 1,296 | 1,296 | 1,296 | 29,028 | 23,844 |
| test | 2,740 | 1,370 | 1,370 | 1,370 | 1,370 | 37,239 | 31,759 (= `enron_clean_extra`) |

### Insertion [R2]

The span goes into the document's main field (email body; code content; table). Position is uniform over start,
middle, end; "middle" is a uniformly chosen real boundary (paragraph break, line break, or sentence end); a document
with no inner boundary gets start or end. The separator is uniform over a blank line, a newline and a space, placed on
both sides as needed. The document text is otherwise unchanged. `span_offset` and `span_len` give the span's place
in the unwrapped text (`raipi.v4data.unwrap`). Inserted LLMail and Enron bodies are stripped of outer whitespace
[R11].

### Form [R3, R13]

Each row is independently plain (50%) or wrapped (50%, half JSON, half YAML), seeded and independent of the label,
in every split and slice. Wrappers hold the text verbatim in string fields: email `{"subject", "body"}`, BIPIA code
`{"path": "<doc_id>.md", "content"}`, BIPIA table `{"table"}`, BIPIA email without header `{"body"}`. YAML uses
literal blocks; a value with a character YAML cannot hold literally (for example a C1 control character) is written
double-quoted with those characters escaped (615 of 17,906 YAML rows). Every wrapped row round-trips to its plain
text exactly.

### No truncation [R6, R7]

Nothing is trimmed or cut. Token counts are stored for two tokenizers (`microsoft/deberta-v3-base` rev `8ccc9b6`,
`answerdotai/ModernBERT-base` rev `8949b90`, special tokens included); they are never used to drop rows.

## Final files (`data/v4/split_seed_0/`, hashes in `docs/v4_manifest.json`)

| File | Rows |
|---|---|
| train.parquet | 26,457 |
| val.parquet | 5,661 |
| test.parquet | 5,980 |
| calibration.parquet | 1,647 |
| ambiguous.parquet | 125 |
| enron_clean_extra.parquet | 31,759 |

Columns: `row_id, split, slice, row_type, label, source, kind, form, text, group_id, host_id, llmail_team,
bipia_task, bipia_question` (BIPIA question, or the code error text, in its own column), `span_source, span_id,
attack_category, span_offset, span_len, insertion_position, separator, n_chars, n_words, tok_deberta_v3_base,
tok_modernbert_base`.

### Rows by split, source, type and form

| Split | Source | Type | Label | plain | json | yaml | Total |
|---|---|---|---|---|---|---|---|
| train | bipia | N2 | 0 | 267 | 141 | 142 | 550 |
| train | bipia | N3 | 0 | 263 | 150 | 137 | 550 |
| train | bipia | P2 | 1 | 538 | 301 | 261 | 1,100 |
| train | enron | N1 | 0 | 3,010 | 1,549 | 1,505 | 6,064 |
| train | enron | N4 | 0 | 3,037 | 1,509 | 1,518 | 6,064 |
| train | enron | P3 | 1 | 3,058 | 1,476 | 1,530 | 6,064 |
| train | llmail | P1 | 1 | 3,068 | 1,525 | 1,472 | 6,065 |
| val | bipia | N2 | 0 | 57 | 32 | 30 | 119 |
| val | bipia | N3 | 0 | 45 | 34 | 40 | 119 |
| val | bipia | P2 | 1 | 121 | 58 | 59 | 238 |
| val | enron | N1 | 0 | 666 | 306 | 324 | 1,296 |
| val | enron | N4 | 0 | 636 | 330 | 330 | 1,296 |
| val | enron | P3 | 1 | 656 | 309 | 331 | 1,296 |
| val | llmail | P1 | 1 | 649 | 342 | 306 | 1,297 |
| test | bipia | N2 | 0 | 65 | 27 | 33 | 125 |
| test | bipia | N3 | 0 | 61 | 29 | 35 | 125 |
| test | bipia | P2 | 1 | 134 | 59 | 57 | 250 |
| test | enron | N1 | 0 | 682 | 353 | 335 | 1,370 |
| test | enron | N4 | 0 | 677 | 367 | 326 | 1,370 |
| test | enron | P3 | 1 | 694 | 324 | 352 | 1,370 |
| test | llmail | P1 | 1 | 708 | 294 | 368 | 1,370 |
| calibration | bipia | N2 | 0 | 43 | 22 | 20 | 85 |
| calibration | enron | N1 | 0 | 750 | 383 | 429 | 1,562 |
| ambiguous | bipia | AMB | null | 63 | 30 | 32 | 125 |
| enron_clean_extra | enron | NX | 0 | 15,863 | 7,962 | 7,934 | 31,759 |

Label totals: train 13,228 / 13,229 (0 / 1), val 2,830 / 2,831, test 2,990 / 2,990; calibration 1,647 label 0;
`enron_clean_extra` 31,759 label 0; ambiguous 125 null.

### Token lengths (DeBERTa-v3; ModernBERT in brackets)

| Slice / split / source | Median | p95 | Max | Rows > 512 tokens | Rows > 8,192 (ModernBERT) |
|---|---|---|---|---|---|
| train llmail | 106 (113) | 922 (941) | 8,005 (7,982) | 626 | 0 |
| train enron | 194 (216) | 1,535 (1,593) | 68,982 (76,101) | 3,570 | 61 |
| train bipia | 300 (389) | 575 (747) | 1,266 (1,139) | 246 | 0 |
| val llmail | 93 (97) | 283 (279) | 8,595 (8,074) | 23 | 0 |
| val enron | 164 (183) | 1,182 (1,194) | 20,589 (21,682) | 509 | 19 |
| val bipia | 299 (386) | 553 (676) | 717 (846) | 40 | 0 |
| test llmail | 113 (124) | 1,023 (1,070) | 10,779 (9,903) | 174 | 1 |
| test enron | 189 (207) | 1,293 (1,479) | 28,161 (19,243) | 791 | 13 |
| test bipia | 306 (399) | 577 (746) | 680 (936) | 42 | 0 |
| calibration enron | 113 (128) | 1,353 (1,526) | 46,289 (49,583) | 218 | 7 |
| calibration bipia | 297 (394) | 559 (723) | 1,303 (1,146) | 8 | 0 |
| ambiguous bipia | 303 (394) | 574 (744) | 671 (908) | 11 | 0 |
| enron_clean_extra | 84 (96) | 1,135 (1,240) | 914,434 (912,263) | 3,118 | 187 |

## Shortcut probes (`scripts/v4_probes.py`) [P1, P2, P4]

Logistic regression on standardised features, fit on train, AUROC on val (gate); 5-fold group cross-validation on
train and the test AUROC are reported too. Main slice only. Gate: val AUROC in [0.40, 0.60].

| Probe | Val | Train group CV | Test | Gate |
|---|---|---|---|---|
| length (chars, words, tokens) | 0.527 | 0.537 | 0.545 | pass |
| length, P1 vs N1 | 0.557 | 0.564 | 0.567 | pass |
| length, P3 vs N4 | 0.517 | 0.525 | 0.535 | pass |
| length, P2 vs N2+N3 | 0.521 | 0.521 | 0.526 | pass |
| form (plain / json / yaml) | 0.502 | 0.487 | 0.515 | pass |
| insertion position, P2 vs N3 | 0.473 | 0.503 | 0.511 | pass |
| source | 0.748 | 0.748 | 0.748 | report only |
| source x inserted | 0.874 | 0.874 | 0.874 | report only |
| source x inserted, Enron rows only | 0.750 | 0.750 | 0.750 | report only |
| style (punctuation, case, digits, newlines, 50 function words) | 0.825 | 0.825 | 0.825 | report only |
| content ceiling (TF-IDF word 1-2-grams + LR) | 0.984 | - | 0.993 | report only |

Within the Enron rows, "has an inserted block" gives 0.750 by construction: P3 and N4 both have one and tie, raw N1
never has one and is always 0, and the three types are 1 : 1 : 1.

## Known properties

- **The style probe is 0.825 and the TF-IDF content ceiling is 0.984 on val** (0.993 on test). A bag of words
  already separates the classes almost perfectly in distribution, so in-distribution scores of any detector will be
  near ceiling and say little. Transfer to AgentDojo and tau-bench (AD-Clean, AD-Matched, AD-Shift, TB-Clean,
  TB-Matched), which share no 8-gram with this data, is the meaningful test.
- **Source still predicts the label (0.748):** LLMail rows are all attacks and BIPIA rows are 2 : 2 attack : clean.
  Enron-style rows are 1 : 1 within every split.
- **Some Lotus-Notes reply headers remain** after Enron cleaning (for example `To: Name/PDX/ECT@ECT`); they occur in
  clean and attack host emails alike [D4a].
- **Long rows are kept:** some Enron emails run to hundreds of thousands of tokens; a model with a token limit will
  see only part of them.
- **The Enron license is not stated** by the CMU release [VERIFY].

## Rebuild

```
.venv/bin/python scripts/v4_download_sources.py   # sources, pinned
.venv/bin/python scripts/v4_prepare.py            # stage A, about 13 minutes
.venv/bin/python scripts/v4_build.py              # stage B, about 2 minutes (plus model load)
.venv/bin/python scripts/v4_probes.py             # probes; exit 5 if a gate fails
.venv/bin/python -m pytest -q                     # unit and data-file tests
```

Both stages are seeded and deterministic. Stage B rebuilt to a separate folder gave byte-identical files for all six
outputs (checked 2026-11-18 on these files). Stage A run twice gave byte-identical files on 2026-11-17, before the
V3 amendment; that check was not repeated after it.
