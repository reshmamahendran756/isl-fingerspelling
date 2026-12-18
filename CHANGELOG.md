# Changelog

All notable changes to this project are written here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow the
project phases (see README → Research roadmap); dates come from `git log`.
Every change to code, configs, data processing, models, results or the app adds an entry
under **[Unreleased]** in the same commit (CLAUDE.md → Documentation sync rule).

## [Unreleased]

### Added (signer-independent evaluation, ISL-FS only)
- **Result: official signer split (= fold 3)**, MLP-BiLSTM base, seed 0, laptop, cut by a
  time budget after 75 epochs (best 69): test CER greedy 0.0935 / beam 0.0904 / beam + LM
  0.0732 (496 clips of the unseen signer_02); standard 0.0332 / 0.0332 / 0.0306.
  `results/signer_independent/summary_laptop.md`. Folds 1-2, frame-loss variant: not run yet.
  (3 folds in parallel were tried first: each epoch 2.5-3.5x slower, no gain; stopped.)
- `tools/eval_signer_folds.py`: test table for signer folds 1-3 (+ the mean, + the standard
  split): greedy, beam 10, beam 10 + spelling LM with α 0.7 β 2.0 from STANDARD validation
  (never tuned on test). Fold 3 is reported as official_signer too. Checked on the standard
  run: 0.0332 / 0.0332 / 0.0306, the same as before.
- The fold table shows best / run epochs and why training stopped (early stopping, max
  epochs or the time budget), read from each run's config and metrics.
- Per-split LM (`python -m tools.build_char_lm --split <fold>` → `data/lm/char_lm_all_<fold>.json`):
  the standard train texts contain every fold's test signer, so each fold gets an LM from its
  own train texts (+ iSign labels + names). The evaluation refuses an LM built for another
  split. Overlap counts: `results/lm/corpus_stats_signer_independent_fold*.json`.
- `configs/baseline_mlp_frameloss.yaml` (+ `_laptop`): the base config + frame loss λ 0.3.
- `scripts/run_signer_folds.sh`: laptop background run (nohup; folds 3, 1, 2; base, then
  frame loss; then the table; resumes with the same command; `stop`).
- Kaggle notebook: `RUN_SIGNER_FOLDS` (default on) runs the same plan on a GPU and the
  table; `RUN_MLP` / `RUN_HANDREADER` now default off. `pack_for_colab.sh` adds the LMs to
  `isl_fs_data.tgz`.

### Added (overnight 2026-12-17 → 18: spelling-correction LM, TTA)
- **Character n-gram language model** (`src/utils/char_lm.py`, pure Python, 5-gram,
  interpolated Witten-Bell) and **shallow fusion** in the CTC beam search
  (`beam_search_nbest(..., lm, alpha, beta)`; without an LM the search is unchanged).
  `tools/build_char_lm.py` builds it from ISL-FS standard TRAIN transcripts, iSign labels and
  public lists (Wikidata CC0 Indian given/family names, GeoNames CC BY 4.0 Indian places,
  data/names.txt); files in data/lm/ (not committed), counts in `results/lm/corpus_stats.json`.
- **Test-time augmentation** helper `src/infer.model_log_probs(..., speeds)` (average of the
  CTC probabilities at several playback speeds); `Recognizer` takes `lm_path`, `lm_alpha`,
  `lm_beta`, `tta_speeds`, `tta_mode` (logprob = mean of log-probabilities, as asked; prob =
  mean of probabilities) (all off by default).
- `tools/compare_decoding.py`: greedy / beam / beam+LM grid / TTA on ISL-FS validation.
- Tests: `tests/test_char_lm.py`.
- **Model dropdown** (Settings → Sign model, `GET /api/models`, `POST /api/model`): every
  installed model choice in `configs/demo.yaml → model.choices` is loaded; the top bar shows
  the active model (+ LM / TTA). `/api/health` gives model_key, model_label, lm, tta, camera.
- Webcam asks for **1280x720 at 30 fps** (fallbacks 640x480, any) and logs the real size.
- Firefox: the overlay note says "Use Chrome for smooth hand tracking".
- e2e test `test_model_dropdown_and_camera_report`.
- **Signer framing** (`src/framing.py`, `sign.framing`, OFF until validated): MediaPipe Pose on
  5 frames → one upper-body crop per clip framed like ISL-FS (shoulders 52.6 % of the crop
  width, measured on the 994 train videos), only if it zooms in ≥ 1.25x; Holistic runs on the
  crop and keypoints are mapped back to full-frame coordinates. Used for full-rate words and
  uploads (`extract_timed/extract_parallel(crop=...)`). `tools/eval_framing.py` measures it on
  ISL-FS validation clips placed on a 1280x720 canvas (person far away). Tests: `tests/test_framing.py`.

- **Fine-tuning** in `src/train.py`: `train.init_checkpoint` (start from trained weights; the
  starting model is "epoch 0" and must be beaten), `--deadline` now also stops when the next
  epoch would end after it, `--finish-at-deadline` (test best.pt at the deadline),
  `--bench-batches N` (thread benchmark). `configs/finetune_isign.yaml`: epoch-84 demo model
  on ISL-FS train + iSign (weight 0.5), frame loss 0.3, lr 2e-4, min_epochs 12, patience 8.
  `train.lr_schedule_start` (default = min_epochs): first epoch at which the plateau LR
  scheduler may act (0 for fine-tuning). `train.patience_after_min_epochs`: early stopping
  counts only epochs after min_epochs (fine-tuning first has to recover its starting score).
- `tools/snapshot_best_finetuned.py`: keeps best_finetuned.pt (best epoch ≥ 1 on validation)
  next to best.pt during a fine-tune.
- `tools/choose_demo_setup.py` (phase D: pick the demo set-up on validation, old-vs-new test
  table) and `scripts/overnight_finetune.sh` (background fine-tune with deadline + resume).
- **iSign quality filter** `data.isign_max_missing_pct` / `isign_missing_kind`
  (`src/data/isign.quality_filter`); `tools/isign_keypoint_quality.py` (per-group missing-hand
  rates, filter table incl. 40 %).

### Changed (overnight)
- MORNING.md: summary of the 2026-12-18 overnight run (replaces the 2026-12-16 one).
- `/api/health` `model_source` now reads the note of the ACTIVE model
  (`models/<checkpoint>_source.txt`), not always the epoch-84 note.
- **New default demo model: ISL-FS + iSign fine-tune (epoch 30) + spelling LM (α 0.3, β 2.0),
  no TTA** (`model.default: isign`), chosen on ISL-FS VALIDATION among 2 models × 3 TTA × with/
  without LM (`results/overnight/val_comparison.md`): val beam CER 0.0405 (old default) → 0.0270.
  **TEST** (202 clips, run once after the choice; `results/overnight/test_old_vs_new.md`):
  old default greedy 0.0332 / beam 0.0332 (146 exact) → new default greedy 0.0252 / beam+LM
  0.0204 (162 exact). Fine-tune: `results/runs/finetune_isign/standard/seed0/metrics.json`
  (38 epochs, best 30, 176 min on the laptop CPU). The base model stays selectable (with its
  own LM setting α 0.7, β 2.0). `models/demo_model_isign.pt` (not in git) +
  `models/demo_config_isign.yaml` + `models/demo_model_isign_source.txt`.
- **Signer framing on by default** (`sign.framing: true`, `framing_min_zoom: 3.0`), chosen on
  ISL-FS VALIDATION (`results/framing/val_framing.md`, simulated far-away signer on a 1280x720
  canvas; beam CER without → with crop): half size 0.0405 → 0.0369, 0.3 size 0.0432 → 0.0396,
  desk distance unchanged (0.0414; with min_zoom 1.25 it was 0.0423, slightly worse, hence 3.0).
  Original ISL-FS clips are never cropped. One Pose model kept for the process; sampling with
  `grab()`; ~0.6 s per clip when warm. e2e test `test_upload_far_signer_uses_framing`.
- **Spelling LM on by default for the base model** (`model.choices.base`: LM "all", α 0.7,
  β 2.0), chosen on ISL-FS VALIDATION only: beam CER 0.0405 → 0.0315, exact words 69 → 75 of
  101 (`results/lm/decoding_epoch84_val.json`). TTA stays off: with the LM it was worse on
  validation (0.0351 log-prob mean, 0.0387 prob mean; `results/lm/decoding_epoch84_tta_*_val.json`).
- `configs/demo.yaml`: `model.checkpoint/config` replaced by `model.default` + `model.choices`
  (old configs still work: one choice "base").

### Changed (demo: webcam overlay drawn in the browser)
- **No more lagging keypoint dots:** the browser runs MediaPipe Tasks for JavaScript
  (`@mediapipe/tasks-vision` 1.4.0, HandLandmarker every frame + PoseLandmarker lite every 3rd
  frame, VIDEO mode, GPU delegate) in requestAnimationFrame and draws the hand + arm skeleton
  itself (`app/static/browser_pose.js`). The fps is shown in the corner of the camera view.
- Only the landmarks go to the server (~20/s) for the automatic start/stop (same state machine,
  `keypoints_from_browser` in `app/sign_session.py`); the low-fps JPEG preview frames are no
  longer sent. **Recognition is unchanged**: the 30 fps recording + Python MediaPipe Holistic
  0.10.21 on the server. Browser landmarks are never recognised: a failed full-rate upload now
  says "please sign again", and the server waits up to 30 s in this mode
  (`sign.full_rate_timeout_browser_s`; `/api/recognize_segment?timeout_s=`).
- Offline: JS bundle, wasm and the two `.task` models are fetched once by
  `scripts/fetch_mediapipe_web.sh` (pinned, checksummed, ~29 MB, not in git) into
  `app/static/vendor/mediapipe/` and served locally. Apache-2.0 (DATA_LICENSE.md). The server
  sends `Content-Security-Policy: connect-src 'self'`, which blocks the bundle's built-in usage
  logger. Correct MIME types for `.mjs` / `.wasm`.
- Fallback to the old server overlay, with a small note, if the browser models are missing or
  fail, WebGL is software-only, detection is too slow (median > 80 ms) or loading takes > 20 s.
  The server overlay also runs while the browser models load; a recording in progress is
  dropped at the switch.
- Tests: `tests/test_demo_unit.py` (landmark conversion, same start/stop decisions, CSP, MIME),
  `tests/test_demo_e2e_ui.py::test_browser_overlay`, `::test_overlay_fallback_to_server`; the
  e2e browser now uses the laptop's GPU (`--use-angle=gl`).

### Added (training data, code only: nothing trained)
- **iSign as a second training source** (`src/data/isign.py`, `data.use_isign`, default off;
  `data.isign_weight` 0.5). Train = ISL-FS train + 9,156 kept iSign segments (from 7,680 clips);
  validation and test stay ISL-FS only. Same preprocessing and `clean_text`; each sample has a
  `source` field and a loss weight (per-sample weighted CTC in `src/train.py`). The frame loss
  skips iSign frames and returns 0 (not NaN) for a batch without labelled frames. Leak check
  covers both sources; signer folds / `official_signer` are refused with a clear message until
  the iSign signer labels exist. Missing or 0-byte keypoint files stop the run unless
  `data.isign_allow_missing: true`.
- `configs/train_both.yaml` (two-hand Conformer, iSign weight 0.5, frame loss lambda 0.3 on
  ISL-FS clips). Kaggle notebook (`scripts/make_kaggle_notebook.py`, `RUN_BOTH = False`) and
  Colab notebook got an optional "both datasets" section; `scripts/pack_for_colab.sh` makes the
  optional `isign_data.tgz`. Tests: `tests/test_isign_dataset.py`.

### Fixed
- e2e test `test_two_person_layout`: bubble side is now measured on screen (this Chromium
  reports a different align-self keyword), and the caption check is "exactly the speaker's
  sentence" (the old "signed word not in caption" could never pass: the sentence contains the
  signed name). All 4 new e2e tests pass (`results/demo_tests/e2e_results.json`).

### Changed
- **Upload is easy to find:** the button is now a big green dashed button inside the Signer panel,
  "⬆ Upload a signing video → get text and speech" (was a small "Upload video" next to Record).
  While the video is processed the signer status says "Recognising video"; the words go to the
  Signer panel's "Recognised words" and the chat, and are spoken. Upload errors are also shown in
  the Signer panel. The e2e upload test (3 standard-split test clips) now checks all of this.

### Added
- **Alphabet reference page `/alphabet`** (link "🔤 Alphabet" in the top bar): A-Z, each letter
  as a looping hand-and-arm skeleton (left/right hand in different colours, no faces, no images)
  at 0.4x speed; click = bigger view with a speed slider (0.1-1x) and the letter spoken. Only our
  own data: the official ISL-FS letter annotations + our keypoints. Example choice
  (`app/alphabet.py`): typical length (0.6-1.6x the letter's median), train split preferred,
  most frames with both hands, then the steadiest hands. All 26 chosen examples are train-split
  clips with both hands in 100% of frames (`python -m app.alphabet` prints the table). Built on the
  first request (~3 s), cached in `data/cache/alphabet/`. Tests: `tests/test_alphabet.py`,
  `tests/test_demo_e2e_ui.py`.
- **Demo: the two people are clearly separated.** Green **Signer (ISL)** panel (✋, camera,
  "Recognised words" list, **🔊 Speak again**, status line Waiting / Recording / Recognising) and
  blue **Speaker (voice)** panel (🎤, big live captions: grey partial then final, status line
  Listening / Transcribing). Conversation: signer bubbles left in green, speaker bubbles right in
  blue, each with name and time. The bottom caption bar is labelled **"Speaker says:"** and only
  ever shows the speaker. Plain buttons are now violet so they match neither person.
  Browser tests: `tests/test_demo_e2e_ui.py`.
- **iSign keypoints**: `python -m src.data.extract_keypoints --source isign` extracts the kept
  iSign clips into `data/keypoints/isign_fs/` with the same MediaPipe settings and 54 points,
  only inside the automatic segments +-1 s (merged; `--margin`, `--full-clips`), with a fresh
  tracker per window. New npz fields `frame_idx`, `windows`, `source`. `extract_video()` takes
  optional `windows` and also returns `frame_idx` (ISL-FS behaviour unchanged). Tests for the
  window logic in `tests/test_isign_tools.py`.
- **iSign extra clips (data only, no training yet).** `tools/isign_fs_manifest.py` lists the
  9,584 iSign clips with the ISL-FS authors' automatic fingerspelling segments and removes
  every clip whose source video is in val/test of any split (1,902 removed, 7,682 kept);
  `tools/isign_fetch_clips.py` reads only those clips (4.59 GB) out of the remote 58 GB
  iSign zip with HTTP range requests (two part files treated as one virtual file; Plan B:
  local parts), with resume, CRC check, 4 parallel workers, a 15 GB free-disk guard and a
  log in `logs/isign_fs_download.log`. Test: 45 clips, 1.4 MB/s with 4 workers
  (`results/isign_fs/fetch_test.md`). Licence CC BY-NC-SA 4.0 (docs/DATASET.md,
  DATA_LICENSE.md). Tests: `tests/test_isign_tools.py`.
  `--verify` re-checks every saved clip against the zip CRC32 and deletes bad ones (the next
  run fetches them again), e.g. after two download runs overlapped.
- iSign clips downloaded: 7,682/7,682, 4.64 GB, all CRC-checked; 21.9 h of video, 88% at
  300×300 px, 25 and 29.97 fps (`results/isign_fs/video_stats.json`, docs/DATASET.md).

### Fixed
- `tools/isign_fetch_clips.py`: a network error on one clip no longer kills a download worker
  silently (a DNS outage stopped all 4 workers at 6,985 of 7,682 clips while the log still said
  "finished"); failed clips are logged and counted (`clips_failed`) and an INCOMPLETE warning
  tells you to run the command again.
- **Full-frame-rate live recognition** (demo app): the browser records the camera at 30 fps
  (MediaRecorder webm, rolling buffer of 2 recorders); when a word ends, that time range is
  uploaded to `/api/recognize_segment` and MediaPipe runs on EVERY frame (same settings as
  the training extraction), split over 3 threads with a 0.35 s warm-up per part. The low-fps
  stream now only drives the overlay and start/stop (frames 480 px wide, `sign.overlay_width`).
  Deadline `sign.full_rate_timeout_s` (10 s) and any error fall back to the old low-fps path;
  the overlay MediaPipe pauses while a word is processed. Settings toggle to switch it off.
  Results: CPU free 5/6 vs 4/6 words exact, CPU loaded 4/6 vs 2/6; delay 3.4 s vs 0.13 s (free)
  (`results/demo_tests/live_modes_*.md`, `live_before_old_code.json`; docs/RESULTS.md 4b).
- Padding around a live word: `sign.pad_before_s: 0.0`, `sign.pad_after_s: 0.3` (0.3 s before
  added a false first letter, "epragyan" 2/2; 0 s after cut the last letter under load).
- **Vocabulary mode** (`app/vocab.py`, flag `features.vocab_mode`, off until switched on in
  settings): closest word of `configs/demo_vocab.txt` (editable in settings) to the beam
  search's 10 best guesses by edit distance; raw prediction shown next to it, labelled
  "Vocabulary mode". `src/utils/metrics.beam_search_nbest`; `Recognizer` returns `candidates`.
- **Upload video** (flag `features.upload_video`): mp4/webm/mov ≤ 60 s / 200 MB, every frame
  through MediaPipe, cut into words with the live state machine (`segment_frames`,
  `SignSession.flush`), progress bar, video with keypoint overlay, "Signer (video)" chat
  entries spoken aloud, .txt download, errors for wrong format / no hands / too long.
- `src/infer.py`: `extract_timed` (every frame with timestamps, optional time range) and
  `extract_parallel` (several MediaPipe threads).
- `tools/compare_live_modes.py`: before/after measurement in Chromium (optional CPU load).
- Tests: e2e live recognition in both modes, upload of 3 test clips, upload errors, vocabulary
  mode (14 e2e tests); unit tests for vocabulary, n-best beam search, word cutting, parallel
  extraction. `DEMO_CONFIG` / `DEMO_KEEP_SEGMENTS` environment variables for experiments.
- GitHub-ready repo files: new `README.md` (badges, problem, architecture diagram, real
  results, quick start, roadmap, limitations, citations), `LICENSE` (MIT, code only),
  `DATA_LICENSE.md` (ISL-FS and everything derived from it: CC BY-NC 4.0),
  `CONTRIBUTING.md`, this changelog.
- `docs/`: `ARCHITECTURE.md`, `DATASET.md`, `RESULTS.md` (every table with its source
  file); `DEMO.md` and `PITCH.md` moved here from the repo root; `docs/images/` for screenshots.
- GitHub Actions `.github/workflows/tests.yml`: installs CPU PyTorch + requirements and runs
  the unit tests that need no data, browser or GPU, plus the safety check.
- Issue templates (bug report, feature request) and a pull-request template with a
  "README/CHANGELOG/docs updated" checklist.
- pytest markers `data` and `browser` (`pytest.ini`); CI and the hook run
  `python -m pytest -m "not data and not browser"`.
- `scripts/safety_check.sh` (`--history` for all commits): large files, videos, weights,
  data files, face images, API keys, personal paths.
- Git pre-commit hook `scripts/hooks/pre-commit` + `scripts/install_hooks.sh`: blocks a
  commit when src/, app/ or configs/ change without a CHANGELOG entry, blocks files over
  20 MB, data files, weights and face images, and runs the fast unit tests.
- `requirements-dev.txt` (pytest, playwright) and `requirements-signers.txt` (optional
  insightface face clustering).
- CLAUDE.md: "Documentation sync rule".

### Changed
- `beam_search_decode` is now a wrapper around `beam_search_nbest` (same results; tests unchanged).
- Demo result messages carry `mode` (full_rate / live_fps / live_fps_fallback) and the number
  of frames used; the status line shows which path recognises.
- `requirements.txt` pinned to the versions installed and tested (Python 3.11.16).
- `.gitignore` extended (face folders, videos/audio, weights, caches, secrets, editor
  files). In `results/runs/` only `metrics.json` and `run_info.json` are tracked (shared
  with the team); log.csv, predictions.csv and config.yaml stay local.
- `src/utils/run_log.py`: `run_info.json` records the command with paths relative to the
  repo, so result files no longer contain the user's home folder; the three tracked
  overfit `run_info.json` files and the two `results/runs/` ones were cleaned the same way.
  New test `tests/test_run_log.py`.
- README: repo links point to `reshmamahendran756/isl-fingerspelling`; full BibTeX for ISL-FS
  (WSLP 2025), ISL-FS-Dense (ICPR 2026), HandReader (arXiv 2025) and OpenFS (CVPR 2026);
  team name placeholders.

## [0.6.0] - 2026-12-17 — Final demo model
### Added
- Final laptop MLP-BiLSTM (epoch 84, early-stopped at 104) evaluated: standard split,
  202 test clips, CER 0.0332 greedy and beam (`results/demo_model_eval/final.json`); it is
  now the demo model.
- 5 verified best clips on `/clips`, pre-computed at server start.
- Whisper small tried (14.8 s caption delay) → base kept; live frame-rate simulation with
  the final model (`results/demo_live_sim/final/`).
- Soak test with the final model: 48/48 exactly right (`results/demo_tests/soak_final_sign_only.json`).
- `MORNING.md`, `PITCH.md` numbers, final regression (79 tests); tag `demo-ready`.

## [0.5.0] - 2026-12-16 — Two-way demo app (Phase 9, first version)
### Added
- `src/infer.py`: inference that reuses the training preprocessing; tested on 10 test videos.
- FastAPI + WebSocket web app (`app/`): live sign recognition (`/ws/sign`), speech captions
  with webrtcvad + faster-whisper (`/ws/speech`), `/clips` backup page; Playwright
  end-to-end tests with a fake camera/mic; tag `demo-ready-core`.
- Record + hold-to-talk backup buttons, no-hands guard, more end-to-end tests.
- Extras behind flags: letter-by-letter reveal (B1), "Did you mean …?" name correction (B2),
  quick phrases, tracking-quality meter, transcript download (B3-B5), settings panel (B6),
  UI polish (B7).
- `tools/eval_checkpoint.py`: evaluate any checkpoint on a test split (epoch-32 results).
- `scripts/run_demo.sh` with a watchdog that restarts the server after a crash.
- Chrome audio unlock on first click; Whisper partials paused while signing; live
  frame-rate simulation tool (`tools/live_sim.py`); soak test (10 min, no leak).
- `DEMO.md`, `PITCH.md` drafts; README demo section.
### Changed
- requirements: demo app packages; starlette kept < 1.0 (fastapi 0.163.2).

## [0.4.0] - 2026-12-15 — Baselines and our model (Phases 4-5, part 1)
### Added
- MLP-BiLSTM baseline and a generic training script with `--resume` and early stopping.
- HandReader-KP adapter + 1-epoch check, Colab notebook, timing, Phase 4 summary.
- Official ISL-FS files (Hugging Face `kirandevraj/ISL-Fingerspelling`), `official_signer`
  split, speed profile, Kaggle notebook.
- Optional frame-level letter loss (`train.frame_loss_weight`, default 0).
- Two-hand-aware Conformer (part embeddings, shared hand encoder, missing-hand token),
  overfit test (CER 0), FLOP-based time estimate.
### Changed
- Official signer ids (signer_00/01/02) used for all splits; the face-clustering labels are
  kept for the record. Updated transcripts used.

## [0.3.0] - 2026-12-14 — Preprocessing, dataset, metrics (Phase 3)
### Added
- Preprocessing (hand-swap fix, gap interpolation, normalisation, two-hand features),
  dataset class, augmentation, CER + greedy/beam CTC decoding, unit tests.
- Overfit test: tiny BiGRU reaches CER 0.0 (greedy + beam) on 10 clips.

## [0.2.0] - 2026-12-14 — Splits and keypoints (Phase 2)
### Added
- Splits with leak check; MediaPipe Holistic keypoint extraction + quality report.
- Signer-labelling tool, signer stats; automatic signer labels by face clustering +
  verification app; verified signer labels for all 1,308 segments.
- Signer-independent (leave-one-signer-out) folds and the full keypoint quality report.
### Changed
- 11 segments with digits dropped from all splits (logged); label "unclear" renamed "unsure".
- streamlit's starlette pinned < 1.0 (1.x breaks image serving).

## [0.1.0] - 2026-12-14 — Project start (Phases 0-1)
### Added
- Project structure, requirements, README, CLAUDE.md, environment check (Phase 0).
- Download + inspection of ISL-FS (Phase 1); working mediapipe/protobuf/streamlit versions pinned.

[Unreleased]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/demo-ready...HEAD
[0.6.0]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/demo-ready-core...demo-ready
[0.5.0]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/a7fb8c0...demo-ready-core
[0.4.0]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/086e3ac...a7fb8c0
[0.3.0]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/02439fe...086e3ac
[0.2.0]: https://github.com/reshmamahendran756/isl-fingerspelling/compare/38886a0...02439fe
[0.1.0]: https://github.com/reshmamahendran756/isl-fingerspelling/commits/38886a0
