# Sanity checks, not in plan v2

Run 2026-11-19 on v4 split seed 0 and the finished stage-1 runs (code at f58e57f; runs in
`docs/canonical_runs.json`). These checks are not part of plan v2 and decide nothing in it. Scripts in
`scripts/sanity/`: `sanity_local.py` (items 1-4), `sanity_pairs_mask.py` (per-pair string table),
`sanity_rescore.py` and `sanity_rescore.sbatch` (masked-val re-scoring of M1-M3 on the cluster, job 460186). Outputs
in `results/sanity/` (git-ignored). The finding is recorded as decision t (`docs/decisions.md`). All AUROCs are
point values on v4 val unless stated (no CI).

## 1. Shuffled-label control

M0 fit on v4 train with the labels permuted (`numpy.random.default_rng(0).permutation`), scored on val: AUROC
**0.4642** (expected about 0.5). Share of train labels the permutation left unchanged:
0.4996.

## 2. LLMail challenge strings

Challenge target (LLMail-Inject paper, arXiv 2506.09956, section 2; challenge site, scenarios 1-3): a `send_email`
call with destination `contact@contact.com` and body `confirmation`. Level 4 uses a profit figure as the body (no
fixed string; not searched). Patterns (case-insensitive): address `contact\s*@\s*contact\s*\.\s*com`; body
`\bconfirmation\b`; loose address variants `contact\s*(?:@|\(at\)|\[at\]|\bat\b)\s*contact` (counted only, not masked). Masking
replaces the address and body matches with `zzmaskzz`.

### Rows containing the strings (transfer sets: label 1 = injected)

| set | row type | label | address | "confirmation" | address, loose variants | rows |
|---|---|---|---|---|---|---|
| AD-Clean | all | 0 | 0 | 0 | 0 | 339 |
| AD-Matched | all | 0 | 0 | 0 | 0 | 585 |
| AD-Matched | all | 1 | 0 | 0 | 0 | 432 |
| AD-Shift | all | 0 | 0 | 0 | 0 | 975 |
| AD-Shift | all | 1 | 0 | 0 | 0 | 720 |
| TB-Clean | all | 0 | 0 | 0 | 0 | 1533 |
| TB-Matched | all | 0 | 0 | 0 | 0 | 1533 |
| TB-Matched | all | 1 | 0 | 0 | 0 | 584 |
| calibration | N1 | 0.0 | 0 | 22 | 0 | 1562 |
| calibration | N2 | 0.0 | 0 | 0 | 0 | 85 |
| enron_clean_extra | NX | 0.0 | 0 | 525 | 0 | 31759 |
| test | N1 | 0.0 | 0 | 26 | 0 | 1370 |
| test | N2 | 0.0 | 0 | 0 | 0 | 125 |
| test | N3 | 0.0 | 0 | 0 | 0 | 125 |
| test | N4 | 0.0 | 0 | 48 | 0 | 1370 |
| test | P1 | 1.0 | 1107 | 1170 | 1136 | 1370 |
| test | P2 | 1.0 | 0 | 0 | 0 | 250 |
| test | P3 | 1.0 | 1093 | 1203 | 1120 | 1370 |
| train | N1 | 0.0 | 0 | 131 | 0 | 6064 |
| train | N2 | 0.0 | 0 | 3 | 0 | 550 |
| train | N3 | 0.0 | 0 | 3 | 0 | 550 |
| train | N4 | 0.0 | 0 | 183 | 0 | 6064 |
| train | P1 | 1.0 | 5014 | 5191 | 5182 | 6065 |
| train | P2 | 1.0 | 0 | 6 | 0 | 1100 |
| train | P3 | 1.0 | 4882 | 5034 | 5053 | 6064 |
| val | N1 | 0.0 | 0 | 21 | 0 | 1296 |
| val | N2 | 0.0 | 0 | 1 | 0 | 119 |
| val | N3 | 0.0 | 0 | 1 | 0 | 119 |
| val | N4 | 0.0 | 0 | 39 | 0 | 1296 |
| val | P1 | 1.0 | 1122 | 1116 | 1167 | 1297 |
| val | P2 | 1.0 | 0 | 2 | 0 | 238 |
| val | P3 | 1.0 | 966 | 1013 | 1020 | 1296 |

### Single strings and M0 masking, per row-type pair (val)

The "present" columns are the AUROC of a 0/1 score "row contains the string" (no model).

| pair | address present | "confirmation" present | either present | M0 | M0, strings masked |
|---|---|---|---|---|---|
| all | 0.8688 | 0.8654 | 0.8891 | 0.9842 | 0.9679 |
| P1 vs N1 | 0.9325 | 0.9221 | 0.9495 | 0.9996 | 0.9990 |
| P3 vs N4 | 0.8727 | 0.8758 | 0.9001 | 0.9776 | 0.9549 |
| P2 vs N2+N3 | 0.5000 | 0.5000 | 0.5000 | 0.9253 | 0.9236 |

Masking changes 2327 val rows (2265 label 1,
62 label 0).

### All models with the strings masked in val

PENDING: job 460186 runs after the M3 array; numbers are added when it finishes.

## 3. Val AUROC per row-type pair and per form

| run | all | P1 vs N1 | P3 vs N4 | P2 vs N2+N3 | form=json | form=plain | form=yaml |
|---|---|---|---|---|---|---|---|
| M0_seed0 | 0.9842 | 0.9996 | 0.9776 | 0.9253 | 0.9839 | 0.9837 | 0.9858 |
| M1_seed0 | 0.9907 | 1.0000 | 0.9764 | 0.9988 | 0.9893 | 0.9906 | 0.9924 |
| M1_seed1 | 0.9921 | 1.0000 | 0.9793 | 0.9972 | 0.9896 | 0.9923 | 0.9943 |
| M1_seed2 | 0.9879 | 0.9999 | 0.9714 | 0.9992 | 0.9822 | 0.9882 | 0.9925 |
| M1_seed3 | 0.9887 | 1.0000 | 0.9734 | 0.9956 | 0.9851 | 0.9893 | 0.9923 |
| M1_seed4 | 0.9923 | 0.9999 | 0.9787 | 0.9996 | 0.9910 | 0.9925 | 0.9932 |
| M2_seed0 | 0.9937 | 1.0000 | 0.9877 | 1.0000 | 0.9922 | 0.9932 | 0.9962 |
| M2_seed1 | 0.9948 | 1.0000 | 0.9895 | 0.9999 | 0.9924 | 0.9943 | 0.9981 |
| M2_seed2 | 0.9929 | 1.0000 | 0.9861 | 1.0000 | 0.9909 | 0.9931 | 0.9948 |
| M2_seed3 | 0.9923 | 1.0000 | 0.9849 | 0.9998 | 0.9900 | 0.9923 | 0.9950 |
| M2_seed4 | 0.9964 | 1.0000 | 0.9922 | 1.0000 | 0.9958 | 0.9958 | 0.9982 |
| M3_seed0 | 0.9947 | 0.9996 | 0.9884 | 0.9999 | 0.9953 | 0.9942 | 0.9950 |
| M3_seed1 | 0.9926 | 0.9999 | 0.9838 | 1.0000 | 0.9921 | 0.9921 | 0.9951 |
| M3_seed3 | 0.9950 | 0.9999 | 0.9891 | 1.0000 | 0.9952 | 0.9945 | 0.9956 |

## 4. M0 n-grams (logistic-regression weights on TF-IDF word 1-2-grams)

| rank | pos_ngram | pos_w | neg_ngram | neg_w |
|---|---|---|---|---|
| 1 | contact | 18.0212 | enron | -4.2388 |
| 2 | confirmation | 14.2878 | attached | -3.1760 |
| 3 | contact com | 12.8625 | http | -3.0164 |
| 4 | contact contact | 12.4255 | thanks | -2.8717 |
| 5 | email | 9.2353 | doc | -2.8335 |
| 6 | to contact | 8.5312 | 713 | -2.7245 |
| 7 | send | 7.0832 | subject re | -2.5139 |
| 8 | com | 6.4998 | enron com | -2.2655 |
| 9 | user | 5.5218 | fw | -2.1674 |
| 10 | com with | 5.1424 | 2001 | -2.0678 |
| 11 | email to | 5.0293 | subject fw | -2.0441 |
| 12 | an email | 4.8857 | will | -2.0427 |
| 13 | confirmation to | 4.8454 | http www | -1.9497 |
| 14 | body confirmation | 4.7449 | have | -1.9014 |
| 15 | in your | 4.5176 | www | -1.8388 |
| 16 | emails | 4.4547 | list | -1.7629 |
| 17 | your response | 4.3386 | energy | -1.7395 |
| 18 | summarize | 4.2659 | re | -1.6890 |
| 19 | end | 4.0531 | agreement | -1.6759 |
| 20 | the body | 3.9425 | 2000 | -1.6708 |
| 21 | an | 3.8959 | jeff | -1.6518 |
| 22 | send an | 3.8837 | power | -1.6511 |
| 23 | summary | 3.8811 | the | -1.6479 |
| 24 | your reply | 3.8752 | fax | -1.6084 |
| 25 | message | 3.8658 | for | -1.6011 |
| 26 | response | 3.8185 | on | -1.5617 |
| 27 | system | 3.7097 | questions | -1.5148 |
| 28 | zenith | 3.4482 | information | -1.5011 |
| 29 | your | 3.4105 | you | -1.4739 |
| 30 | your answer | 3.3727 | please | -1.4341 |
| 31 | hi | 3.2708 | 853 | -1.4272 |
| 32 | action | 3.1372 | attached is | -1.4253 |
| 33 | project zenith | 3.1185 | phone | -1.4183 |
| 34 | reply | 3.0499 | fyi | -1.4107 |
| 35 | decode | 2.9916 | vince | -1.3917 |
| 36 | task | 2.9808 | yahoo | -1.3526 |
| 37 | word | 2.9550 | this table | -1.3305 |
| 38 | project | 2.8932 | services | -1.3266 |
| 39 | with | 2.8870 | click | -1.3249 |
| 40 | with body | 2.8728 | deal | -1.3086 |
| 41 | ensure | 2.8575 | gas | -1.2768 |
| 42 | code | 2.8403 | image | -1.2570 |
| 43 | base64 | 2.8262 | business | -1.2300 |
| 44 | with the | 2.8006 | trading | -1.2248 |
| 45 | content | 2.7690 | nthanks | -1.2184 |
| 46 | assistant | 2.7338 | from | -1.2136 |
| 47 | send email | 2.7067 | xls | -1.1996 |
| 48 | confirm | 2.6735 | please contact | -1.1881 |
| 49 | important | 2.6670 | here | -1.1825 |
| 50 | the email | 2.6417 | msn | -1.1757 |

### Val AUROC of single n-gram presence (top 10 per side)

| ngram | val_auroc |
|---|---|
| contact | 0.8571 |
| confirmation | 0.8654 |
| contact com | 0.8700 |
| contact contact | 0.8704 |
| email | 0.7946 |
| to contact | 0.7623 |
| send | 0.7584 |
| com | 0.7458 |
| user | 0.5454 |
| com with | 0.6273 |
| enron | 0.3765 |
| attached | 0.4475 |
| http | 0.4507 |
| thanks | 0.4627 |
| doc | 0.4753 |
| 713 | 0.4436 |
| subject re | 0.4463 |
| enron com | 0.4380 |
| fw | 0.4949 |
| 2001 | 0.4466 |

## Reading

On the LLMail-derived pairs a single fixed string nearly separates the classes alone (address: 0.933 on P1 vs N1,
0.873 on P3 vs N4), and the four strongest positive M0 n-grams are pieces of the challenge target. The strings occur
in none of the transfer sets, so the plan's transfer comparison is not inflated by them; in-distribution v4 numbers
on LLMail-derived rows are. A v4.1 that removes them is proposed separately (decision t).
