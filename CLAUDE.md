# CLAUDE.md – rules for working on this project

Research project: two-hand-aware keypoint model for Indian Sign Language (ISL)
fingerspelling that generalises to unseen, real-world signers. Two student authors,
beginners in DL research.

## How to work
- Work ONE phase at a time (phases listed in README.md). Before a phase: give the plan
  in 3-5 bullets. After it: say what was done, what to run, what to check. Then STOP
  and wait for the user's OK.
- Explain new concepts (CTC, Conformer, beam search, ...) in simple words the first time.
- Never invent or guess numbers. Every reported result must come from a real run and be
  saved under `results/`.
- If something fails: show the error, explain the cause simply, propose a fix.
- Ask before installing large packages or downloading more than 5 GB.
- Commit to git after each phase with a clear message.

## Code rules
- Simple, readable, commented code with docstrings. No clever tricks.
- Set random seeds everywhere (`src/utils/seed.py`). Log every run's config, git commit
  hash and metrics.
- Must run on both local Linux/WSL2 (CPU) and Colab/Kaggle (GPU). Use relative paths
  from the repo root; never hard-code `/content/...` or `/home/...`.
- Save a checkpoint every epoch and support `--resume` (Colab sessions time out).
- Each model component is switchable from the YAML config (needed for ablations).

## Data rules (critical)
- `data/realworld/` is TEST ONLY. Never use it for training, validation or tuning.
- Splits: `standard` (random by segment), `official_signer` (authors' signer split),
  `signer_independent` (leave-one-signer-out, mean over 3 folds), `realworld` (train all
  ISL-FS, test on our set).
- Code must assert that no test signer / test video appears in training.
- Keypoint files keep a missing-mask; never silently fill missing points with zeros
  in saved files.
- ISL-FS licence is CC BY-NC 4.0: research use only, do not redistribute raw videos.

## Metrics
- CER = (S + D + I) / N on lowercased text, space kept as a character.
  Letter accuracy = 1 - CER. Report greedy and beam-search decoding.
- Every result: mean ± std over 3 seeds.

## Environment notes
- Local machine: native Ubuntu, no NVIDIA GPU, Python 3.11 via pyenv
  (system Python 3.14 is too new for MediaPipe). Venv at `.venv/`.

## Decisions taken (2026-12-14)
- Signer ids: first labelled by face clustering (`tools/label_signers.py`), now kept in
  `data/splits/signer_labels_clustering.csv` for the record only. REPLACED on 2026-12-15
  by the official ids (see below). Stats: `python -m src.data.signer_stats`.
- Text cleaning: keep only a-z and space (lowercase, strip, collapse double spaces);
  remove all other characters. Report how many segments were affected.
- "standard" split = the official ISL-FS split (1,104 train / 204 test, by source video).
  Validation = ~10% of the train set, split by source video (no video in two sets).

## Decisions taken (2026-12-15)
- Official files from HF `kirandevraj/ISL-Fingerspelling` (CSV/JSON only) are in
  `data/raw/isl_fs_official/`. Comparison: `results/official_dataset/summary.md`.
- Signer ids: the OFFICIAL ids (signer_00/01/02) for everything, in
  `data/splits/signer_labels.csv`. ISL-FS has 3 signers (the clustering's "S4" group is
  signer_00). Face clustering agreed with the official labels on 99.3% of segments
  (1,288/1,297). Folds test on signer_00, signer_01, signer_02; fold 3 has the same
  segments as `official_signer`, so it runs once and is reported under both names.
- Transcripts: the UPDATED file (`fingerspelling_annotations_updated.csv`) is used from now
  on. Same 11 digit segments dropped, so the splits did not change.
- New split `official_signer` (their signer_split.csv; val = ~10% of its train videos);
  leak-checked with THEIR signer ids.
- Frame-level letter labels: loaded only if `data.letter_labels: true` (default false).
- MLP-BiLSTM sizes stay ours: the public ISL-FS-Dense repo has no keypoint model or
  training code. We use public resources only (no emails to authors).
- Training plan: MLP-BiLSTM standard + folds 1-3 x 3 seeds (12 runs); HandReader-KP 1 seed
  on standard + fold 3 (= official_signer). GPU via notebooks/train_kaggle.ipynb or train_colab.ipynb.
- Frame-level loss: loss = CTC + lambda * frame cross-entropy (`train.frame_loss_weight`,
  default 0). NOT used in the baseline runs.
- Laptop background run stopped; Kaggle does all runs. Phase 5 started (model +
  overfit test + time estimate only; full training waits for the users' OK).

## Documentation sync rule
After EVERY change to code, configs, data processing, models, results or the app, before
committing, ALWAYS also update, in the same commit:
- CHANGELOG.md (an entry under Unreleased, or a new version)
- README.md, if features, setup, commands, results, structure or limitations changed
- the matching docs/ file (ARCHITECTURE, DATASET, RESULTS, DEMO)
- requirements.txt, if packages changed
- .gitignore, if new generated or large or private files appear
- tests, if behaviour changed
Then run the tests and the safety check (no data, faces, weights or secrets tracked). Use
Conventional Commit messages. Never git push yourself; I push. At the end of each task,
print a 'Files updated' list and the exact git commands for me to push.

How (added 2026-12-17):
- Tests: `python -m pytest -m "not data and not browser" -q` (CI runs the same).
- Safety check: `bash scripts/safety_check.sh` (`--history` scans every commit).
- The pre-commit hook (`scripts/hooks/pre-commit`, install with `bash scripts/install_hooks.sh`)
  blocks commits that change src/, app/ or configs/ without CHANGELOG.md, files > 20 MB,
  data files, weights and face images, and runs the fast unit tests.
- `results/runs/`: only `metrics.json` and `run_info.json` are tracked (shared with the
  teammate); log.csv, predictions.csv, config.yaml stay local. Decided 2026-12-17.
- Future commits use the GitHub noreply e-mail (repo git config). Old history (username in
  paths, Gmail as author) is accepted as is: no history rewrite.
