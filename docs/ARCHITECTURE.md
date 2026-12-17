# Architecture

How a fingerspelled word becomes text and speech, and how speech becomes captions.
Every setting named here lives in a YAML file under `configs/` (training) or in
`configs/demo.yaml` (the app), so each part can be switched off for an ablation.

## 1. Overview

```mermaid
flowchart LR
  subgraph Sign["Signer → hearing person"]
    CAM[Webcam] --> MP[MediaPipe Holistic<br/>54 keypoints / frame]
    MP --> PRE[Preprocessing<br/>normalise, features]
    PRE --> MOD[MLP-BiLSTM + CTC]
    MOD --> BEAM[Beam search]
    BEAM --> TXT[Text]
    TXT --> TTS[Speech]
  end
  subgraph Speech["Hearing person → signer"]
    MIC[Microphone] --> VAD[VAD<br/>webrtcvad]
    VAD --> WH[Whisper<br/>faster-whisper base, int8]
    WH --> CAP[Live captions]
  end
```

The same code runs in training and in the app: `src/infer.py` imports the training
preprocessing, so the live model sees exactly the features it was trained on.

## 2. Keypoints (`src/data/extract_keypoints.py`)

- **MediaPipe Holistic 0.10.21** (model complexity 1) finds the body, hands and face in each
  video frame. We keep **54 points** per frame: left hand 0-20, right hand 21-41, upper-body
  pose 42-53 (MediaPipe pose points 11-22). Same layout as HandReader.
- "Left" always means the **signer's own** left hand.
- Saved as `.npz` with `kp` of shape (T, 54, 3) and a `mask`. Missing points are NaN in `kp`
  and 0 in `mask`; they are **never** silently filled with zeros in saved files.
- Why missing hands matter: a hand is missing in 6.28% of ISL-FS frames, and in 21.97% of
  frames when the hands are closest (`results/keypoints/summary.md`).

## 3. Preprocessing (`src/data/preprocess.py`, switches in `configs/base.yaml → preprocess`)

| Step | Switch | What it does |
|---|---|---|
| Hand-swap fix | `swap_fix` | puts a hand back on its own side when MediaPipe swapped left/right |
| Gap interpolation | `interpolate`, `max_gap: 5` | fills missing-hand gaps of ≤ 5 frames with straight lines |
| Normalisation | `normalize` | centre on the shoulder midpoint, divide by shoulder width |
| Depth | `use_z: false` | MediaPipe z is noisy; x, y only by default |
| Velocities | `velocity` | change of every point since the previous frame |
| Two-hand features | `two_hand_features` | wrist-to-wrist distance, 25 fingertip-to-fingertip and 10 fingertip-to-other-hand distances (37 numbers) |

With every step on, one frame becomes **255 numbers** (54 × 2 positions = 108, velocities
108, two-hand features 37, hand-present flags 2; `results/preprocess/summary.md`).
Missing values become 0 **only inside the model input**, together with the hand flags.

**Augmentation** (training only, `configs/base.yaml → augment`): speed 0.7-1.3×, rotation
±15°, scale, shift, jitter, mirror (flip x and swap hands), hand dropout (hide a hand for
5-15 frames, right hand more often), time masking. Pictures: `results/augment_check/`.

## 4. Models (`src/models/`)

### MLP-BiLSTM + CTC (baseline, the current demo model)
`src/models/mlp_bilstm.py`, `configs/baseline_mlp.yaml`. Our re-implementation of the
ISL-FS-Dense keypoint baseline; the layer sizes are **our** choice (no public code).

```
per frame : features → [Linear → LayerNorm → ReLU → Dropout] × 2   (256 units)
over time : BiLSTM, 2 layers, 192 units per direction
per frame : Linear → 28 scores (CTC blank, space, a-z)
```
1,712,668 parameters. "Baseline mode": our two-hand features, hand-swap fix, interpolation
and hand dropout are **off**, so the later comparison with our model is fair.

**CTC (Connectionist Temporal Classification)** in simple words: the model outputs one
letter guess (or "blank" = nothing) for every frame. CTC training sums over all the ways
those per-frame guesses can collapse into the right word (merge repeats, drop blanks), so we
do not need to know at which frame each letter starts.

### Two-hand-aware Conformer + CTC (our model, in progress)
`src/models/twohand_conformer.py`, `configs/twohand_conformer.yaml` (switch table at its top).
- Separate embeddings for each body part (hands, pose, two-hand features), with one
  **shared hand encoder** for both hands.
- A learned **"hand missing" token** replaces a hand that MediaPipe lost.
- **Conformer** encoder (4 layers, d_model 192, 4 heads, convolution kernel 15): a
  Transformer layer (each frame looks at all frames) plus a convolution (looks at nearby
  frames), which suits short, fast hand movements.
- Optional frame-level letter loss: `loss = CTC + λ · frame cross-entropy`
  (`train.frame_loss_weight`, default 0 = off).

2,420,828 parameters. The overfit test reaches CER 0 on 10 clips; **full training has not
been run yet** (`results/phase5_summary.md`).

### HandReader-KP (external baseline)
`src/baselines/handreader_kp.py` adapts [HandReader](https://github.com/ai-forever/HandReader)
(clone into `baselines/HandReader`, commit 77d390d) to our keypoints and splits.

## 5. Decoding (`src/utils/metrics.py`)

- **Greedy:** take the best symbol in every frame, merge repeats, drop blanks.
- **Beam search** (width 10): keep the 10 most likely partial words at every frame instead of
  only one, so a slightly less likely letter early on can still win. Both are reported.
- **CER** = (substitutions + deletions + insertions) / reference characters, lowercased,
  space counted as a character. Letter accuracy = 1 − CER.

## 6. Training (`src/train.py`)

AdamW with gradient clipping, learning rate halved after 8 epochs without
improvement, early stopping after 20 epochs without a better validation CER (MLP-BiLSTM; never before
epoch 30). A checkpoint is saved every epoch; `--resume` continues after a Colab/Kaggle
timeout. Every run writes `log.csv`, `metrics.json`, `predictions.csv`, `config.yaml` and
`run_info.json` (config, git commit, versions) to `results/runs/<model>/<split>/seed<k>/`
(only `metrics.json` and `run_info.json` are in git). Seeds are set in `src/utils/seed.py`. A **leak check** asserts
that no test signer / test video is in training and that `data/realworld/` is never used.

## 7. The demo app (`app/`, settings in `configs/demo.yaml`)

```mermaid
flowchart LR
  subgraph Browser["Browser (Chrome, plain HTML/JS)"]
    CAM[Webcam 640x480] -->|JPEG ~20 fps| WS1
    MIC[Microphone] -->|16 kHz PCM| WS2
    UI[Chat + big captions<br/>+ speechSynthesis]
  end
  subgraph Server["Python server (FastAPI, laptop CPU, offline)"]
    WS1["/ws/sign"] --> MP[MediaPipe Holistic<br/>latest frame only]
    MP --> SM[Recording state machine<br/>hands up → down/still]
    SM --> RS[Resample to 30 fps]
    RS --> PRE[Training preprocessing<br/>normalise + features]
    PRE --> MOD[MLP-BiLSTM + CTC<br/>beam search]
    WS2["/ws/speech"] --> VAD[webrtcvad]
    VAD --> STT[faster-whisper base int8]
  end
  MOD -->|text + confidence| UI
  STT -->|partial / final captions| UI
  MP -->|keypoints for overlay| UI
```

- **Sign side** (`app/sign_session.py`): recording starts when a wrist is above its elbow
  for 5 frames, and stops when the hands drop (0.8 s), stay still (1 s) or after 8 s. The
  clip is resampled to 30 fps (training frame rate), then preprocessed and decoded.
- **Speech side** (`app/speech.py`): webrtcvad (fallbacks: silero, energy) cuts the audio
  into phrases (0.8 s of silence ends one); faster-whisper base int8 transcribes them
  (English and Hindi auto-detect; Hindi not yet verified). Partial captions every 1.5 s.
- **Speech output**: the browser voice (speechSynthesis), or the server's offline pyttsx3
  voice if the browser has none.
- Extras, each with a flag in `configs/demo.yaml → features`: letter reveal, "Did you
  mean …?" name correction (`data/names.txt`), quick phrases, tracking-quality meter,
  transcript download, settings panel. Backup page `/clips` plays test-set videos through
  the same pipeline.
- Everything runs **offline** on the laptop CPU (`scripts/test_offline.sh`).
