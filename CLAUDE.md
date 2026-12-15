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
- Signer ids: released ISL-FS has none. We label them ourselves with
  `streamlit run tools/label_signers.py` -> `data/splits/signer_labels.csv`
  (+ consistency check of 20 multi-segment videos). Official ids were later found on HF
  and compared (see 2026-12-15). Stats: `python -m src.data.signer_stats`.
- Text cleaning: keep only a-z and space (lowercase, strip, collapse double spaces);
  remove all other characters. Report how many segments were affected.
- "standard" split = the official ISL-FS split (1,104 train / 204 test, by source video).
  Validation = ~10% of the train set, split by source video (no video in two sets).

## Decisions taken (2026-12-15)
- Official files from HF `kirandevraj/ISL-Fingerspelling` (CSV/JSON only) are in
  `data/raw/isl_fs_official/`. Their signer ids match ours except 9 segments (3 videos);
  comparison: `results/official_dataset/summary.md`. Our signer labels are NOT changed.
- Transcripts: the UPDATED file (`fingerspelling_annotations_updated.csv`) is used from now
  on. Same 11 digit segments dropped, so the splits did not change.
- New split `official_signer` (their signer_split.csv; val = ~10% of its train videos);
  leak-checked with THEIR signer ids.
- Frame-level letter labels: loaded only if `data.letter_labels: true` (default false).
- MLP-BiLSTM sizes stay ours: the public ISL-FS-Dense repo has no keypoint model or
  training code. We use public resources only (no emails to authors).
- Training plan: MLP-BiLSTM 5 splits x 3 seeds; HandReader-KP 1 seed on standard +
  official_signer. GPU via notebooks/train_kaggle.ipynb or train_colab.ipynb.
