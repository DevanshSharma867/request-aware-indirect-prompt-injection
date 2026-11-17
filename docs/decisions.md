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
