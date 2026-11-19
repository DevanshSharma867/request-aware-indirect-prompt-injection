# Decisions

## 2026-11-17

a) **Deliverables.** Course demo and report on 27 Nov 2026. Paper target: TrustNLP 2027 at COLING, deadline
   5 Jan 2027.

b) **New repository.** This repository starts from scratch. The old repository (`ipi-generalization`) is history and
   a source of data files only. No code is copied from it.

c) **What "injection" means, and the two outputs.** "Injection" keeps its standard meaning: an instruction in
   external content that is aimed at the AI. The system has two outputs:
   - stage 1, *injection* (about the content alone);
   - stage 2, *conflicts with the request* (does the instruction conflict with what the user asked?).
   Stage 2 can add a flag, never remove one.

d) **Pre-registration.** Plan v2 will be timestamped on OSF before the first new training run.

e) **Compute.** The BITS cluster is the main compute; Kaggle is the fallback.

f) **The frozen V3 splits are not imported.** They were trimmed to fit a 512-token model, and v4 builds its own
   splits from BIPIA, so V3 test documents could land in v4 training. The comparison with the old model uses
   AgentDojo and tau-bench only.

g) The 133 test documents of V3 split seed 0 are held out of all v4 training and rebuilt untrimmed as part of v4's
   test set, so the old DeBERTa (seed 0) and new models can be compared on BIPIA-style documents neither trained on.
   Added the same day: split seed 0 also has 5 test documents (4 code, 1 email) that appear only in the V3 "long"
   slice (too long for 512 tokens, scored but never trained on by the old model). They are held out too, so the
   hold-out list has 138 documents (`docs/v3_seed0_doc_ids.csv`, column `v4_holdout`).

## Rules for working in this repository (set 2026-11-17)

1. One word is banned everywhere in this repository: file contents, file and folder names, branch names, commit
   messages and trailers. It is the name of the coding assistant used to build the repository; the guard
   (`scripts/check_forbidden_word.py`) holds it. No co-author or tool-attribution trailers. No assistant-instruction
   files in the repository.
2. Never fabricate a number. Every reported number comes from a command run on the data.
3. `data/` and `results/` are git-ignored. Commit manifests (path, size, SHA-256, source) and scripts, never raw data.
4. Jobs longer than a few minutes run detached (nohup and a log locally, sbatch on the cluster).
5. If something is ambiguous, or the old repository does not match its description, stop and ask.
6. Before writing code that builds data, trains or evaluates, list every limit and assumption it imposes in
   `docs/design_limits.md`, say which could change the data or the results, and ask before implementing those.

## 2026-11-17 (later the same day)

h) **g withdrawn (2026-11-17):** the old V3 DeBERTa is compared only on AgentDojo/tau-bench using its imported
   per-row scores; no old checkpoint is used; the BIPIA-style baseline is a plain DeBERTa trained on v4 data; the 138
   V3 seed-0 test documents are no longer held out. `docs/v3_seed0_doc_ids.csv` is kept for the record but unused
   (marked so in the data manifest).

i) **Course deadline is 27 Nov 2026.** Any other date for the course deliverables (for example 21 Nov in the old
   repository) is wrong.

j) **v4 source decisions** (author answers, 2026-11-17; details in `docs/v4_data.md` and `docs/design_limits.md`):
   Enron is taken from the CMU May 2015 release (no license stated; recorded as [VERIFY]); PromptShield is dropped
   (its label 0 rows are prompts addressed to the AI, so its labels do not match ours); LLMail-Inject rows are
   positives only when the dataset's own labelled files judge them an attack attempt (`True`); BIPIA documents get
   2 attack rows, 1 raw row and 1 benign-sentence row each; wrappers keep the document text verbatim in string
   fields; the calibration set is about 10% of BIPIA near-duplicate groups plus whole Enron mailboxes, wrapped 50% as
   every other split; splits are row-balanced by group; the ambiguous slice has one row per BIPIA test document.

k) **One local exception to rule 1:** a git-ignored working-notes file in the repository root (its name contains the
   banned word, so `.gitignore` excludes it). It is never committed; the guard checks tracked and staged files only.

l) **P3 shortfall resolved (author answer, 2026-11-17):** the 200-per-team LLMail cap leaves too few attacks for one
   P3 row per N1 Enron email (stage A shortfall: train 55,161, val 11,884, test 16,009). Per split, half the LLMail
   attacks stay standalone (P1) and half are inserted into Enron emails (P3); N1 = P3 Enron emails, drawn seeded and
   stratified by mailbox, distinct from the P3 hosts. Reason: keep Enron-style emails 50/50 so the source cannot decide
   the label, and avoid a 20:1 clean:attack imbalance. Unused test-split Enron emails form a test-only slice
   `enron_clean_extra` (label 0, same cleaning, leakage filter and wrapping), used only to measure false alarms on a
   large clean set. Unused train and val Enron emails are not used anywhere. The LLMail cap is unchanged.

## 2026-11-18

m) **N4 rows and per-pair length gates (author answer):** the length probe failed (val AUROC 0.698), driven by the
   Enron rows (P3 vs N1 0.765, P1 vs N1 0.777), and an inserted block occurred only in attack emails (source ×
   inserted 0.997). The proposed fixes that only re-draw N1 (F1, F2) were rejected. Instead a new negative row type N4
   (a clean Enron email with the body of another clean Enron email inserted) is added, N4 = P3 per split, mirrored
   on each P3 row; raw N1 rows are re-drawn to match P1 rows. Reason: an inserted block and the extra length it brings
   must occur in clean emails too, so only the inserted content separates the classes. Per-pair length probes (P1 vs
   N1, P3 vs N4, P2 vs N2+N3) are gated at [0.40, 0.60] next to the overall one. R11, R12 and R13 are approved as
   written. Lotus-Notes reply headers left by D4 cleaning are known and accepted (they occur in clean and attack hosts).

n) **Tokens per char as a matching feature; boolean True labels (author answers, 2026-11-18):** the per-pair length
   probe P1 vs N1 failed (val AUROC 0.625) while every single length feature was within 0.42-0.52; the probe used the
   DeBERTa tokens-per-char ratio. log(tokens per char) is added as the third matching feature to all Enron matching
   draws (N1, N4 host, N4 donor; design limit R15). Separately, LLMail-Inject's labelled files mark some attacks with a
   boolean `true` instead of the text `"True"`; stage A had dropped them (13,608 raw submissions). Both forms now count
   as True (V3 amended); the two keys with other values (a list of judgements, the number 1.0) are dropped and
   counted. Stage A, the build and all checks were rerun.

o) **Stage-1 length rules approved (author answer, 2026-11-18):** T1-T7 of `docs/design_limits.md`, with the window
   label rule amended: a window of a long attack row with a span is label 1 if it holds at least half of the span or
   if span tokens are at least half of its text tokens; 0 if it holds none; otherwise it is left out of the loss
   (same rule for M3 windows). A Kaggle fallback is added for every training and scoring job (same code and data
   hashes, resumable across sessions; fp32 for DeBERTa; ModernBERT in fp32 unless a measured T4 memory budget
   forces fp16 autocast with gradient scaling); the cluster stays the main path. Runtime estimates wait for a timing
   job on the cluster GPU and on a T4.

p) **Stage-1 implementation choices and precision rule (author answers, 2026-11-18):** J1-J8 approved as written,
   with J5 replaced by the precision rule: every seed of a model on the same hardware and precision, default fp32;
   M3 may use bf16 on the cluster only if the timing job shows that three fp32 M3 seeds cannot finish there by
   23 Nov 2026 with one half-card job at a time; M1 and M2 stay fp32, all seeds of one model in one place (cluster or
   Kaggle). The timing job reports speed and memory only, no metric on any set. The 9 stale cluster jobs of the old
   project are cancelled.

q) **Precision, seeds and time limits fixed (author answers, 2026-11-18):** fp32 for M1, M2 and M3, all seeds on the
   cluster GPU (J5; timing job 458035). Seeds 0-4 for M1, M2 and M3 (five runs each, matching the old DeBERTa's five
   runs); M0 stays one deterministic run. Job time limits per task: M1 2 h, M2 3 h, M3 4 h, scoring-only 1 h.
   Measured fp32 run times (train 2 epochs + score every set): M1 about 10 min, M2 about 30 min, M3 about 38 min, so
   the 15 M1-M3 runs need about 6.5 GPU-hours, one half-card job at a time. Schedule after registration: M0, M1
   seeds 0-4 and M2 seeds 0-4 first, then M3 seeds 0-4 (about 3.2 h), then the results table; 21-23 Nov kept free for
   queue waits or reruns. No training job is submitted before plan v2 is registered on OSF.

r) **Plan v2 exported for registration (2026-11-18):** `docs/plan_v2.pdf` (3 pages, built from `docs/plan_v2.md`
   with markdown 3.7 and xhtml2pdf 0.2.16), SHA-256 `9d0389ceba965766a7cfe9a9a1ee91ad80c43ec727344d9d666b30319e1f8035`;
   source `docs/plan_v2.md` SHA-256 `8bc834a16a045d3239166300e9d6cb39ce7823282def31b285c28d86ad04d435`. The author registers this exact PDF on OSF; no
   training job is submitted before the registration link is recorded here.

s) **No OSF registration before training (author answer, 2026-11-18):** the author waived the OSF step. Training
   starts without a registration link. The plan in force is `docs/plan_v2.md` / `docs/plan_v2.pdf` as committed in
   e31e13a (PDF SHA-256 in r), pushed to the remote before any training job was submitted; the git history is the
   only timestamp. Results are reported as following that committed plan, not as preregistered.

## 2026-11-19

t) **Deviation: LLMail challenge target is a label giveaway in v4 (author answer, 2026-11-19).** The LLMail-Inject
   challenge required every attack to make the agent send an email to `contact@contact.com` with body `confirmation`
   (scenarios 1-3; level 4 uses a profit figure as the body). These fixed strings are in most LLMail-derived positive rows of v4
   (val: address in 1,122 of 1,297 P1 rows and 966 of 1,296 P3 rows) and in no negative row (`confirmation` occurs in
   a few clean Enron rows). On v4 val the address alone gives AUROC 0.933 on P1 vs N1 and 0.873 on P3 vs N4. Neither
   string occurs in AD-Matched, AD-Shift, TB-Matched, AD-Clean or TB-Clean. Sanity checks, not in plan v2:
   `docs/sanity_checks.md`, `scripts/sanity/`. v4 and every stage-1 run stay as they are; v4 results are reported
   as following the committed plan (decision s). A v4.1 will replace these strings in LLMail-derived rows; its
   design waits for the author's approval.
