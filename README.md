# Real-World ISL Fingerspelling Recognition (Two-Hand-Aware Model)

Recognise Indian Sign Language (ISL) **fingerspelling**: spelling a word letter by letter
with hand shapes. Most ISL letters use **both hands**, and the hands often touch.

Earlier ISL fingerspelling datasets only include 3 news interpreters. This project:

1. Builds a **two-hand-aware keypoint model** (body normalisation, hand-to-hand interaction
   features, missing-hand robustness, Conformer encoder + CTC loss) meant to generalise
   to new signers.
2. Records a **real-world test set** (10-20 ordinary signers, webcam/phone). Used for
   testing only.
3. Compares the model with baselines (MLP-BiLSTM, HandReader-KP, optionally OpenFS) and runs ablations.
4. Ships a **two-way demo** for service counters: sign → text → speech, and speech → text.

## Setup

### Local (Linux / WSL2)
```bash
# Python 3.10 or 3.11 is required (MediaPipe does not support 3.13+ yet)
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
pip install -r requirements.txt
sudo apt install ffmpeg      # needed to read some videos and for Whisper
```

### Colab / Kaggle
Open the notebook in `notebooks/` (added in a later phase). It clones this repo, installs
`requirements.txt`, and saves checkpoints to Google Drive so a session timeout does not lose work.

## Data pipeline (run from the repo root, with `.venv` active)
```bash
python -m src.data.download              # 1. ISL-FS videos + csv -> data/raw/isl_fs/ (1.8 GB)
                                         #    + official csv/json -> data/raw/isl_fs_official/
python -m src.data.official_compare      #    official files vs ours -> results/official_dataset/summary.md
python -m src.data.inspect_dataset       # 2. dataset statistics -> results/dataset_summary/
python -m src.data.make_splits           # 4. standard + leave-one-signer-out splits (with leak check)
python -m src.data.extract_keypoints     # 5. MediaPipe Holistic keypoints -> data/keypoints/isl_fs/
python -m src.data.keypoint_report       # 6. missing-hand report + overlay videos -> results/keypoints/
# Signer labels: official ids in data/splits/signer_labels.csv (written by make_splits).
# Our earlier face clustering (kept for the record in data/splits/signer_labels_clustering.csv):
#   python -m src.signers.sample_frames && python -m src.signers.embed_faces \
#     && python -m src.signers.cluster_faces && streamlit run tools/label_signers.py
```
Phase 3 (preprocessing, dataset, metrics):
```bash
python -m pytest tests -q                # unit tests: CER, CTC decoding, preprocessing
python -m src.data.preprocess_report     # feature size, swap fix / interpolation counts -> results/preprocess/
python -m src.data.augment               # before/after pictures -> results/augment_check/
python -m src.overfit_test               # tiny BiGRU must memorise 10 clips -> results/overfit/
```
Phase 4 (baselines; see `results/phase4_summary.md`):
```bash
# one run (saves last.pt every epoch; --resume continues after a crash or timeout)
python -m src.train --config configs/baseline_mlp.yaml --split standard --seed 0 --resume
# standard + 3 folds x 3 seeds (fold 3 = official_signer), in the background (survives closing the terminal)
# (--threads 2 is fastest on this laptop, see results/speed/profile_mlp_bilstm.md;
#  the default is one thread per physical core)
bash scripts/run_background.sh baseline_mlp --config configs/baseline_mlp.yaml --threads 2
tail -f logs/baseline_mlp.log                       # progress (Ctrl+C = stop watching)
grep "=====" logs/baseline_mlp.log                  # finished runs
kill $(cat logs/baseline_mlp.pid)                    # stop; the same command later resumes
python -m src.aggregate_results --runs results/runs/baseline_mlp --model mlp_bilstm   # -> results/baselines.csv
# HandReader-KP: git clone https://github.com/ai-forever/HandReader baselines/HandReader
#   (commit 77d390d), then the same commands with configs/handreader_kp.yaml
# where does an epoch's time go? -> results/speed/
python -m src.profile_epoch --config configs/baseline_mlp.yaml --threads 1 2 4 8
# GPU: bash scripts/pack_for_colab.sh, then notebooks/train_kaggle.ipynb (Kaggle, guide in
#   results/phase4_summary.md) or notebooks/train_colab.ipynb (Colab)
```
Splits: `standard`, `signer_independent_fold1-3` (leave-one-signer-out with the official
signer ids signer_00/01/02); `official_signer` (the authors' signer-independent split) holds
the same segments as fold 3, so it is not trained separately. Optional frame-level letter labels:
`data.letter_labels: true` in a config (off by default).
Phase 5 (our model; see `results/phase5_summary.md`):
```bash
python -m pytest tests/test_phase5.py -q                              # feature groups + model checks
python -m src.overfit_test --config configs/overfit_twohand.yaml      # must reach CER 0
python -m src.overfit_test --config configs/overfit_twohand_frameloss.yaml
python -m src.count_flops --configs configs/baseline_mlp.yaml configs/twohand_conformer.yaml
python -m src.train --config configs/twohand_conformer.yaml --split standard --seed 0 --resume  # NOT run yet
```
Every part of the model is switched in `configs/twohand_conformer.yaml` (table at its top).
Optional frame-level letter loss: `train.frame_loss_weight` (lambda, default 0).
Run outputs: `results/runs/<model>/<split>/seed<k>/` (log.csv, metrics.json,
predictions.csv, config.yaml, run_info.json); weights in `checkpoints/` (not in git).

All preprocessing and augmentation switches are in `configs/base.yaml`; experiment configs
start with `base: configs/base.yaml` and list only what they change.

Keypoint extraction (step 5) options: `--workers N` (default: half the CPU threads),
`--model-complexity {0,1,2}` (default 1), `--limit N` (only N random videos, for testing).
It is safe to stop and re-run: finished videos are skipped, failures go to
`results/keypoints/failed.txt`. On this laptop (i5-13420H, 6 workers), the 1,308
videos are estimated to take about 50 minutes and use about 80 MB.

Each keypoint file holds `kp` (T, 54, 3): left hand 0-20, right hand 21-41, upper-body
pose 42-53 (MediaPipe pose 11-22). Missing points are NaN in `kp` and 0 in `mask`.
"Left" always means the signer's own left hand (not the left side of the image).

## Folder structure
```
configs/            YAML configs, one per experiment
data/raw/isl_fs/    ISL-FS videos + annotations (downloaded, not in git)
data/raw/isl_fs_dense/  ISL-FS-Dense, if it becomes available (optional)
data/realworld/     OUR real-world test set (TEST ONLY, not in git)
data/keypoints/     extracted MediaPipe keypoints (.npz)
data/splits/        split definitions (.json, committed to git)
src/data/           download, keypoint extraction, dataset, augmentation
src/models/         baselines + our two-hand Conformer
src/train.py        training (with resume-from-checkpoint)
src/evaluate.py     evaluation (CER, greedy + beam search)
src/utils/          metrics, seeding, logging
baselines/          external repos (HandReader, OpenFS), cloned, not committed
tools/record_app.py webcam tool to record volunteers (with consent screen)
app/demo.py         Streamlit two-way demo
notebooks/          Colab notebooks
results/            metrics tables, plots, logs
checkpoints/        model weights (not in git)
```

## Phases
| # | Phase | Status |
|---|-------|--------|
| 0 | Folder structure, requirements, git init, GPU check | done |
| 1 | Download + inspect ISL-FS | done (signer labels missing, see below) |
| 2 | Keypoint extraction + missing-landmark report | done (3 signers; official signer ids since 2026-12-15) |
| 3 | Dataset class, splits, metrics, tiny overfit test | done (overfit CER 0.0) |
| 4 | Baselines: MLP-BiLSTM, HandReader-KP | in progress (code + Kaggle notebook done; GPU runs pending, see results/phase4_summary.md) |
| 5 | Our two-hand-aware Conformer | in progress (model + overfit test done; full training not started, see results/phase5_summary.md) |
| 6 | Ablations | |
| 7 | Recording app for volunteers | |
| 8 | Real-world evaluation + error analysis | |
| 9 | Demo app (two-way conversation) | first version 2026-12-17: FastAPI + WebSockets web app instead of Streamlit (see below, DEMO.md) |
| 10 | Paper tables and figures | |

## Two-way demo app (`app/`, see DEMO.md)
```bash
bash scripts/run_demo.sh          # starts the server in the background -> http://localhost:8000 (Chrome)
bash scripts/run_demo.sh stop     # stop;  log: logs/demo_server.log
python -m pytest tests/test_demo_unit.py -q      # fast unit tests (state machine, VAD, names)
python -m pytest tests/test_demo_e2e.py -v       # real browser tests (Playwright, fake camera/mic)
bash scripts/test_offline.sh                     # the same with no network at all
python -m src.infer --n 10                       # model on 10 test videos (MediaPipe on the mp4)
python -m tools.live_sim --n 20                  # effect of the live frame rate on CER
```
Signer side: webcam → MediaPipe Holistic (same settings, same 54 points, same preprocessing as
training: `src/infer.py` imports the training code) → recording starts when a hand is raised
above the elbow, stops when the hands drop / stay still → resampled to 30 fps → model + beam
search → text, spoken aloud. Speaker side: microphone → webrtcvad → faster-whisper (base,
int8) → live captions. Settings in `configs/demo.yaml` (every extra has a feature flag).
The demo model is a single-seed MLP-BiLSTM laptop run (`models/`, not committed); it is a
demo, not a paper result.

## Data and licence
ISL-FS ([project page](https://kirandevraj.github.io/ISL-Fingerspelling/),
Hugging Face `salik2610/ISL-Fingerspelling`; the authors' own copy with updated transcripts,
signer split and letter boundaries: `kirandevraj/ISL-Fingerspelling`) is licensed **CC BY-NC 4.0**: research
use only. Raw videos are never committed to this repo.

## Metric
Character Error Rate: CER = (substitutions + deletions + insertions) / number of reference
characters. Letter accuracy = 1 − CER. Text is lowercased and spaces count as characters.
Every result is reported as mean ± std over 3 random seeds.
