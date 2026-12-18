# Two-Hand-Aware ISL Fingerspelling Recognition

*Fingerspelled names to speech, speech to captions: a two-way assistant for Indian Sign
Language users at real-world service counters.*

[![Python 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data licence: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](DATA_LICENSE.md)
[![tests](https://github.com/reshmamahendran756/isl-fingerspelling/actions/workflows/tests.yml/badge.svg)](https://github.com/reshmamahendran756/isl-fingerspelling/actions/workflows/tests.yml)

> Replace `reshmamahendran756/isl-fingerspelling` in this file, CONTRIBUTING.md and CHANGELOG.md after creating the GitHub repo.

## The problem
At a bank, hospital, railway or police counter, a Deaf person and a clerk who does not
sign must exchange **names, places and short answers**. Names have no sign of their own:
they are **fingerspelled**, letter by letter. Interpreters are rare: the Indian Sign
Language Research and Training Centre (ISLRTC) reports only **about 300 certified ISL
interpreters** in India, as cited by the ISLTranslate paper (Joshi et al., 2023).

ISL fingerspelling is hard for computers: **most letters use both hands**, and the hands
touch or overlap, so hand trackers lose one of them (in our measurements, a hand is
missing in 22% of frames when the hands are closest). Public ISL fingerspelling data
contains only **3 news interpreters**, so models may not work for ordinary people.

## What the app does
- **Sign → speech:** webcam → hand/body keypoints → our recogniser → text in the chat,
  spoken aloud. Recording starts by itself when the hands are raised; each word is then
  recognised from the full 30 fps recording, like the training videos.
- **Video → speech:** upload a video (≤ 60 s); every fingerspelled word in it is recognised.
- **Speech → captions:** microphone → voice detection → Whisper → big live captions.
- **Two clearly separate people on screen:** a green **Signer (ISL)** panel (camera, recognised
  words, Speak again) and a blue **Speaker (voice)** panel (live captions); the conversation shows
  signer bubbles on the left and speaker bubbles on the right; the bottom bar shows only
  "Speaker says: …".
- Runs **fully offline on a laptop CPU** in Chrome (`http://localhost:8000`).

<!-- Screenshot / GIF: put it in docs/images/ (see docs/images/README.md) and uncomment:
![Two-way demo](docs/images/demo.png) -->
*Screenshot placeholder: `docs/images/demo.png` (to be added; must not show ISL-FS interpreters).*

## Features
- Live fingerspelling recognition from the webcam (MediaPipe Holistic + MLP-BiLSTM + CTC beam search),
  **at the full camera frame rate**: a rolling 30 fps recording in the browser; MediaPipe runs on
  every frame of each word (3 threads), with an automatic fallback to the live frames if the CPU is too busy
- Automatic start/stop of a recording from the hand position, plus a manual **Record** button
- **Smooth webcam overlay drawn in the browser** (MediaPipe Tasks for JS, hands + pose on the GPU,
  fps shown in the corner); only its landmarks go to the server, for the start/stop. Recognition
  still uses Python MediaPipe Holistic on the 30 fps recording. Falls back to the server overlay
  (with a note) if the browser models cannot load
- **Upload a signing video → get text and speech** (big button in the Signer panel; mp4/webm/mov, ≤ 60 s): words found with the same hands-up/down logic, shown with
  a keypoint overlay, added to the chat, spoken, downloadable as text
- **Spelling correction** with a character language model (names + places; shallow fusion in
  the beam search, tuned on validation; on by default) — separate from the optional
  **Vocabulary mode**: choose the closest word from an editable list (clearly labelled)
- **Signer framing**: if the signer is far from the camera, each word is cropped to the upper
  body (framed like the training videos) before hand tracking
- **Model choice** in Settings (all installed models; the top bar shows the active one); the
  webcam is asked for 1280x720 at 30 fps
- Live speech captions (webrtcvad + faster-whisper base, int8) with a **Hold to talk** backup
- Spoken output (browser voice, offline pyttsx3 fallback)
- Letter-by-letter reveal coloured by confidence; "Did you mean …?" name correction
- Quick phrases, hand-tracking quality meter, transcript download, settings panel (all behind flags)
- `/clips` backup page: test videos through the same pipeline
- `/alphabet` reference page: one real ISL-FS example per letter as an animated hand skeleton
  (official letter annotations + our keypoints; speed slider, letter spoken)
- Research code: keypoint extraction, preprocessing with missing-hand handling, leak-checked
  signer-independent splits, baselines (MLP-BiLSTM, HandReader-KP), our two-hand Conformer

## Architecture
```mermaid
flowchart LR
  CAM[Webcam] --> MP[MediaPipe Holistic<br/>54 keypoints]
  MP --> PRE[Preprocessing<br/>normalise + features]
  PRE --> MOD[MLP-BiLSTM + CTC]
  MOD --> BEAM[Beam search]
  BEAM --> TXT[Text]
  TXT --> TTS[Speech]
  MIC[Microphone] --> VAD[VAD]
  VAD --> WH[Whisper]
  WH --> CAP[Captions]
```
Details (preprocessing, models, CTC, decoding, the app): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results
Real numbers only, each from a file in `results/`. All tables: [docs/RESULTS.md](docs/RESULTS.md).

| Model | Split | Test clips | Seeds | Greedy CER | Beam CER | Letter accuracy | Source |
|---|---|---|---|---|---|---|---|
| MLP-BiLSTM (baseline, epoch 84) | `standard` | 202 | 1 | 0.0332 | 0.0332 | 96.7% | `results/runs/baseline_mlp_laptop/standard/seed0/metrics.json`, `results/demo_model_eval/final.json` |
| + iSign fine-tune (epoch 30; **demo default**) | `standard` | 202 | 1 | 0.0252 | 0.0252 | 97.5% | `results/runs/finetune_isign/standard/seed0/metrics.json` |
| + spelling LM (α 0.3, β 2) | `standard` | 202 | 1 | – | **0.0204** | **98.0%** | `results/overnight/test_old_vs_new.md` |
| MLP-BiLSTM base (new signer, from scratch, time-capped at 75 epochs) | `official_signer` (= fold 3) | 496 | 1 | 0.0935 | 0.0904 (0.0732 + LM) | 91.0% | `results/signer_independent/summary_laptop.md` |

Exact words (beam): 146/202 → 162/202 with fine-tune + LM. Every choice was made on the
validation set (`results/overnight/val_comparison.md`); test was run once afterwards.

> ⚠️ The `standard` split (the official ISL-FS split by video) has the **same 3 signers in
> train and test**. This is **not** a new-signer result, and it is one seed (the paper
> will report mean ± std over 3 seeds). New signer: only the official signer split (= fold 3)
> so far, 1 seed, cut by time (published ISL-FS-Dense: 14.3 %, different set-up; see
> docs/RESULTS.md 4e). Folds 1-2 and real-world results: **not run yet**.

Live pipeline (same model, standard test clips): 7/10 exact on test videos run through
MediaPipe (`results/demo_infer/final/summary.json`); a clip looped for 5 min as the webcam
was recognised 48/48 times (`results/demo_tests/soak_final_sign_only.json`).
Full-frame-rate live recognition vs the old low-fps frames (3 test clips × 2 runs as a fake
webcam): CPU free 5/6 vs 4/6 words exact (84 vs 40 frames per word, but 3.4 s vs 0.13 s delay);
CPU fully loaded 4/6 vs 2/6 (`results/demo_tests/live_modes_*_final.md`, details in docs/RESULTS.md 4b).

## Quick start
### 1. Install (Linux / WSL2, Python 3.10 or 3.11)
```bash
git clone https://github.com/reshmamahendran756/isl-fingerspelling.git isl-fingerspelling && cd isl-fingerspelling
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
pip install -r requirements.txt -r requirements-dev.txt
sudo apt install ffmpeg                    # video reading + Whisper
bash scripts/install_hooks.sh              # pre-commit hook (contributors)
python -m pytest -m "not data and not browser" -q    # fast unit tests
```
On Colab/Kaggle (GPU): `notebooks/train_colab.ipynb` / `notebooks/train_kaggle.ipynb`.

### 2. Get the dataset (not in this repo)
ISL-FS is downloaded from Hugging Face (`salik2610/ISL-Fingerspelling` videos, 1.8 GB;
`kirandevraj/ISL-Fingerspelling` official CSV/JSON). Licence CC BY-NC 4.0.
```bash
python -m src.data.download              # -> data/raw/isl_fs/ + data/raw/isl_fs_official/
python -m src.data.inspect_dataset       # statistics -> results/dataset_summary/
python -m src.data.make_splits           # splits + leak check -> data/splits/ (already committed)
```
Optional extra data: 7,682 iSign clips with automatically found fingerspelling (4.59 GB,
CC BY-NC-SA 4.0, gated: accept the terms on Hugging Face and run `hf auth login` first).
Only the needed clips are read out of the remote 58 GB zip (see docs/DATASET.md):
```bash
python -m tools.isign_fs_manifest        # clip list + source-video leak check -> data/raw/isign_fs/manifest.csv
python -m tools.isign_fetch_clips --list-only   # size check
nohup python -m tools.isign_fetch_clips --workers 4 > /dev/null 2>&1 &   # resumable; log: logs/isign_fs_download.log
python -m tools.isign_fetch_clips --verify      # afterwards: CRC check, deletes bad clips (re-run to refetch)
nohup python -m src.data.extract_keypoints --source isign --workers 6 > logs/isign_keypoints.log 2>&1 &   # ~6.5 h, resumable
```

### 3. Extract keypoints
```bash
python -m src.data.extract_keypoints     # MediaPipe Holistic -> data/keypoints/isl_fs/ (~50 min on a laptop)
python -m src.data.keypoint_report       # missing-hand report -> results/keypoints/
```

### 4. Train
```bash
python -m src.train --config configs/baseline_mlp.yaml --split standard --seed 0 --resume
# all splits x 3 seeds in the background:
bash scripts/run_background.sh baseline_mlp --config configs/baseline_mlp.yaml --threads 2
python -m src.aggregate_results --runs results/runs/baseline_mlp --model mlp_bilstm
```
Checkpoints: `checkpoints/<model>/<split>/seed<k>/` (`last.pt` every epoch, `best.pt`).

### 5. Run the demo
```bash
cp checkpoints/baseline_mlp/standard/seed0/best.pt models/demo_model.pt   # your trained model
bash scripts/fetch_mediapipe_web.sh      # once, with internet: browser overlay files (~29 MB, Apache-2.0)
bash scripts/run_demo.sh                 # -> open http://localhost:8000 in Chrome
bash scripts/run_demo.sh stop
```
`models/demo_config.yaml` must match the model's config (it is the `baseline_mlp` config).
Demo script, tuning and backup plan: [docs/DEMO.md](docs/DEMO.md). Pitch: [docs/PITCH.md](docs/PITCH.md).

<details>
<summary>More commands (reports, overfit tests, HandReader, Conformer, browser tests)</summary>

```bash
python -m src.data.official_compare      # official files vs ours -> results/official_dataset/
python -m src.data.preprocess_report     # feature size, swap fix / interpolation counts
python -m src.data.augment               # augmentation pictures -> results/augment_check/
python -m src.overfit_test               # tiny BiGRU must memorise 10 clips
python -m src.overfit_test --config configs/overfit_twohand.yaml
python -m src.count_flops --configs configs/baseline_mlp.yaml configs/twohand_conformer.yaml
python -m src.profile_epoch --config configs/baseline_mlp.yaml --threads 1 2 4 8
python -m tools.eval_checkpoint --help   # evaluate any checkpoint on a test split
# HandReader-KP: git clone https://github.com/ai-forever/HandReader baselines/HandReader (commit 77d390d)
python -m src.train --config configs/handreader_kp.yaml --split standard --seed 0 --resume
python -m src.train --config configs/twohand_conformer.yaml --split standard --seed 0 --resume  # not run yet
python -m src.train --config configs/train_both.yaml --split standard --seed 0 --resume  # ISL-FS + iSign from scratch; not run yet
python -m src.train --config configs/finetune_isign.yaml --split standard --seed 0 --threads 2  # fine-tune epoch 84 + iSign (done)
python -m tools.choose_demo_setup val|test|install "<note>"  # val comparison, test table, install
# demo checks
python -m src.infer --n 10               # model on 10 test videos (MediaPipe on the mp4)
python -m tools.live_sim --n 20          # effect of the live frame rate on CER
python -m tools.compare_live_modes --port 8000 --runs 2 [--cpu-load 12 --tag loaded]  # old vs full-rate live
python -m tools.build_char_lm [--download]        # spelling LM (data/lm/), sources in data/lm/SOURCES.md
python -m tools.build_char_lm --split signer_independent_fold1   # LM from one fold's train texts
bash scripts/run_signer_folds.sh                  # signer folds 3,1,2 (base, + frame loss) on the laptop, background
python -m tools.eval_signer_folds [--where kaggle]   # fold table: greedy / beam / beam + LM
python -m tools.compare_decoding --model models/demo_model.pt --config models/demo_config.yaml \
    --tag epoch84 --lm all --alpha 0.5 0.7 --beta 1 2   # greedy / beam / beam+LM on validation
python -m tools.eval_framing --workers 4           # signer framing on validation (far-away signer)
playwright install chromium && python -m pytest tests/test_demo_e2e.py -v
python -m pytest tests/test_demo_e2e_ui.py -v   # two-person layout, alphabet page, upload button
bash scripts/test_offline.sh             # browser tests with no network
bash scripts/safety_check.sh             # nothing private tracked
```
</details>

## Project structure
```
app/                 two-way demo: FastAPI server, sign + speech sessions, static web page
configs/             YAML configs: base, baselines, our Conformer, overfit tests, demo app
data/splits/         split definitions + signer ids (committed); data/raw, keypoints, cache: local only
data/realworld/      our real-world recordings (TEST ONLY, never committed)
docs/                architecture, dataset, results, demo script, pitch, images
models/              demo model config (weights *.pt and Whisper models: local only)
notebooks/           Colab and Kaggle training notebooks
results/             reports, plots, result summaries; results/runs/: only metrics.json + run_info.json in git
scripts/             run_demo.sh, background training, safety check, git hooks, Colab packing
src/data/            download, keypoint extraction, preprocessing, augmentation, dataset, splits
src/models/          MLP-BiLSTM, two-hand Conformer, BiGRU (overfit test)
src/baselines/       HandReader-KP adapter
src/signers/         face-clustering signer labels (historical; official ids used now)
src/utils/           metrics (CER, CTC decoding), seeding, config, run logging
src/                 train.py, evaluate.py, infer.py, overfit / profiling / aggregation scripts
tests/               unit tests (pytest) + browser end-to-end tests (Playwright)
tools/               env check, checkpoint evaluation, signer labelling app, live sim, soak test
baselines/           external repos (cloned, not committed)
checkpoints/         training checkpoints (local only)
```

## Research roadmap
| # | Phase | Status |
|---|---|---|
| 0-3 | Setup, ISL-FS download + inspection, keypoints, splits, preprocessing, metrics | done |
| 4 | Baselines: MLP-BiLSTM, HandReader-KP | code done; laptop single-seed run done; GPU 3-seed runs pending |
| 5 | **Two-hand-aware Conformer** (two-hand features, missing-hand token, hand dropout) | model + overfit test done; training not started |
| 6 | Ablations (every part switchable in YAML) | planned |
| 4-6 | **Signer-independent folds** (leave-one-signer-out, 3 folds × 3 seeds) | splits ready; not run yet |
| 7-8 | **Real-world test set** (10-20 ordinary signers, test only) + error analysis | planned |
| 9 | Two-way demo app | first version done (2026-12-17) |
| 10 | Paper tables and figures | planned |

## Limitations
- The model is trained on **3 news interpreters** only (ISL-FS).
- The reported CER is on the `standard` split, where test signers are also in training,
  with one seed. **Live accuracy on new signers is not yet evaluated.**
- **Hindi captions are untested** with real speakers (only English was verified).
- Live recognition needs free CPU: full-frame-rate recognition takes ~3-5 s per word on a free
  CPU and up to 10 s on a busy one (then it falls back to the less accurate live frames).
- The spelling LM prefers name-like letter sequences: unusual spellings can be "corrected" to a
  more common name. Its gain was measured on 101 validation clips only.
- Signer framing was validated on simulated far-away signers (shrunk training-style clips),
  not on real far-away webcam recordings.
- Vocabulary mode always answers with a list word: it is a demo aid, not accuracy.
- Fingerspelling only (no full ISL signs or sentences).
- Weights and keypoints are CC BY-NC (derived from ISL-FS): research use only.

## Licence
- **Code:** MIT ([LICENSE](LICENSE)).
- **ISL-FS and everything derived from it** (videos, keypoints, trained weights,
  predictions): **CC BY-NC 4.0**, non-commercial research use only
  ([DATA_LICENSE.md](DATA_LICENSE.md)). No videos, keypoints or weights are in this repo.

## Credits
- **ISL-FS** (R et al., WSLP 2025) and **ISL-FS-Dense** (R et al., ICPR 2026): the dataset,
  official transcripts, signer split and letter boundaries ([project page](https://kirandevraj.github.io/ISL-Fingerspelling/)).
- **HandReader** (Korotaev et al., 2025): keypoint layout and the HandReader-KP baseline
  ([GitHub](https://github.com/ai-forever/HandReader)).
- **OpenFS** (Cha et al., CVPR 2026): fingerspelling recognition baseline we compare against (optional).
- **MediaPipe** (Google): hand and body keypoints.
- **Whisper** (OpenAI) via **faster-whisper**: speech recognition.
- **ISLTranslate** (Joshi et al., 2023): source of the interpreter figure.

## Citation
If you use this code, please cite the works it builds on:

```bibtex
@inproceedings{r-etal-2025-continuous,
  title     = {Continuous Fingerspelling Dataset for {I}ndian {S}ign {L}anguage},
  author    = {R, Kirandevraj and Kurmi, Vinod K. and Namboodiri, Vinay P. and Jawahar, C. V.},
  booktitle = {Proceedings of the Workshop on Sign Language Processing (WSLP), co-located with IJCNLP-AACL 2025},
  pages     = {33--38},
  year      = {2025},
  address   = {IIT Bombay, Mumbai, India},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.wslp-main.6/}
}

@inproceedings{kirandevraj2026dense,
  title     = {Dense Frame Annotations for Low-Resource {ISL} Fingerspelling Recognition},
  author    = {R, Kirandevraj and Kurmi, Vinod K. and Namboodiri, Vinay P. and Jawahar, C. V.},
  booktitle = {Pattern Recognition - 28th International Conference, ICPR 2026, Proceedings},
  publisher = {Springer},
  year      = {2026}
}

@article{korotaev2025handreader,
  title   = {{HandReader}: Advanced Techniques for Efficient Fingerspelling Recognition},
  author  = {Korotaev, Pavel and Surovtsev, Petr and Kapitanov, Alexander and Kvanchiani, Karina and Nagaev, Alexander},
  journal = {arXiv preprint arXiv:2505.10267},
  year    = {2025}
}

@inproceedings{cha2026openfs,
  title     = {{OpenFS}: Multi-Hand-Capable Fingerspelling Recognition with Implicit Signing-Hand Detection and Frame-Wise Letter-Conditioned Synthesis},
  author    = {Cha, Junuk and Kim, Jihyeon and Park, Han-Mu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
  note      = {arXiv:2602.22949}
}

@article{lugaresi2019mediapipe,
  title   = {{MediaPipe}: A Framework for Building Perception Pipelines},
  author  = {Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and McClanahan, Chris and
             Uboweja, Esha and Hays, Michael and Zhang, Fan and Chang, Chuo-Ling and
             Yong, Ming Guang and Lee, Juhyun and Chang, Wan-Teh and Hua, Wei and
             Georg, Manfred and Grundmann, Matthias},
  journal = {arXiv preprint arXiv:1906.08172},
  year    = {2019}
}

@inproceedings{radford2023whisper,
  title     = {Robust Speech Recognition via Large-Scale Weak Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and
               McLeavey, Christine and Sutskever, Ilya},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year      = {2023}
}

@inproceedings{joshi2023isltranslate,
  title     = {{ISLTranslate}: Dataset for Translating {I}ndian {S}ign {L}anguage},
  author    = {Joshi, Abhinav and Agrawal, Susmit and Modi, Ashutosh},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2023},
  year      = {2023}
}
```

## Team
- <NAME 1>
- <NAME 2>

Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
