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
| 2 | Keypoint extraction + missing-landmark report | |
| 3 | Dataset class, splits, metrics, tiny overfit test | |
| 4 | Baselines: MLP-BiLSTM, HandReader-KP | |
| 5 | Our two-hand-aware Conformer | |
| 6 | Ablations | |
| 7 | Recording app for volunteers | |
| 8 | Real-world evaluation + error analysis | |
| 9 | Streamlit demo app | |
| 10 | Paper tables and figures | |

## Data and licence
ISL-FS ([project page](https://kirandevraj.github.io/ISL-Fingerspelling/),
Hugging Face `salik2610/ISL-Fingerspelling`) is licensed **CC BY-NC 4.0**: research
use only. Raw videos are never committed to this repo.

## Metric
Character Error Rate: CER = (substitutions + deletions + insertions) / number of reference
characters. Letter accuracy = 1 − CER. Text is lowercased and spaces count as characters.
Every result is reported as mean ± std over 3 random seeds.
