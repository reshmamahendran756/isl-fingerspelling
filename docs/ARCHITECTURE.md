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
- **Spelling-correction LM (optional, 2026-12-18)** (`src/utils/char_lm.py`): a character
  5-gram language model (pure Python, interpolated Witten-Bell smoothing) learned from
  ISL-FS TRAIN transcripts, iSign labels and public lists of Indian given names, surnames
  (Wikidata, CC0) and places (GeoNames, CC BY 4.0); built by `tools/build_char_lm.py` into
  `data/lm/` (not in git; sources in `data/lm/SOURCES.md`). "Shallow fusion": the beam
  search ranks texts by log P_ctc + α·log P_lm + β·length, plus α·log P_lm(end of text).
  α, β and the LM variant are tuned on ISL-FS VALIDATION only (`tools/compare_decoding.py`).
  Without an LM (or α = β = 0) the search is exactly the plain beam search.
  For the signer folds, each fold uses an LM built from ITS train texts only
  (`--split <fold>`; the standard train set contains every fold's test signer), with
  the α, β chosen on standard validation (`tools/eval_signer_folds.py`).
- **Test-time augmentation (optional)** (`src/infer.model_log_probs`): the clip is also run
  at 0.9x and 1.1x speed (same time resampling as the training augmentation); the outputs
  are stretched back to the original length and their probabilities averaged.

## 6. Training (`src/train.py`)

AdamW with gradient clipping, learning rate halved after 8 epochs without
improvement, early stopping after 20 epochs without a better validation CER (MLP-BiLSTM; never before
epoch 30). A checkpoint is saved every epoch; `--resume` continues after a Colab/Kaggle
timeout. Every run writes `log.csv`, `metrics.json`, `predictions.csv`, `config.yaml` and
`run_info.json` (config, git commit, versions) to `results/runs/<model>/<split>/seed<k>/`
(only `metrics.json` and `run_info.json` are in git). Seeds are set in `src/utils/seed.py`. A **leak check** asserts
that no test signer / test video is in training and that `data/realworld/` is never used.

**Second source, iSign** (`data.use_isign`, off by default; `src/data/isign.py`,
`configs/train_both.yaml`; prepared 2026-12-17, not trained yet). The TRAIN set gets the kept
iSign segments (cut out of each clip's keypoints by the segment times, then the same
preprocessing and text cleaning); validation and test stay ISL-FS only. Every sample has a
`source` ("isl_fs" / "isign") and a loss weight: CTC per sample × weight (1 for ISL-FS,
`data.isign_weight` = 0.5 for iSign), then averaged. The frame loss only uses ISL-FS frames
(iSign frames are -100 = ignored; a batch with no labelled frame gives 0, not NaN). The leak
check covers both sources (no iSign segment from a val/test source video, no uid clash) and
refuses the signer-independent splits until the iSign clips have signer labels.
Quality filter `data.isign_max_missing_pct` (e.g. 40): segments where a hand is missing in more
than that share of frames are left out (`isign_missing_kind`: any / both hands).

**Fine-tuning** (`train.init_checkpoint`, `configs/finetune_isign.yaml`): start from a trained
checkpoint (e.g. the epoch-84 demo model) instead of random weights; a new frame head starts
random. The starting model is scored as "epoch 0", so fine-tuning has to beat it on
validation to replace `best.pt`. `--deadline <unix time>` stops between epochs when the next
epoch would end after it; `--finish-at-deadline` then tests `best.pt` and writes the metrics.

## 7. The demo app (`app/`, settings in `configs/demo.yaml`)

```mermaid
flowchart LR
  subgraph Browser["Browser (Chrome, plain HTML/JS)"]
    CAM[Webcam 30 fps] -->|JPEG 480x360, ~20 fps| WS1
    CAM --> REC[MediaRecorder webm<br/>rolling buffer]
    MIC[Microphone] -->|16 kHz PCM| WS2
    UI[Chat + big captions<br/>+ speechSynthesis]
    UP[Upload video] --> API2
  end
  subgraph Server["Python server (FastAPI, laptop CPU, offline)"]
    WS1["/ws/sign"] --> MP[MediaPipe Holistic<br/>latest frame only]
    MP --> SM[Recording state machine<br/>hands up → down/still]
    SM -->|word ended: t0..t1| REC
    REC -->|that part of the recording| API1["/api/recognize_segment"]
    API1 --> MPF[MediaPipe on EVERY frame<br/>3 threads]
    API2["/api/upload_video"] --> MPF
    MPF --> CUT[cut into words<br/>same state machine]
    MPF --> RS[Resample to 30 fps]
    CUT --> RS
    RS --> PRE[Training preprocessing]
    PRE --> MOD[MLP-BiLSTM + CTC<br/>beam search]
    MOD --> VOC[optional: vocabulary mode]
    WS2["/ws/speech"] --> VAD[webrtcvad]
    VAD --> STT[faster-whisper base int8]
  end
  VOC -->|text + confidence| UI
  STT -->|partial / final captions| UI
  MP -->|keypoints for overlay| UI
```

### Sign side: two streams (since 2026-12-17)
1. **Overlay stream** (`/ws/sign`). Default (`sign.browser_overlay: true`, evening of
   2026-12-17): the **browser** runs MediaPipe Tasks for JavaScript (`app/static/browser_pose.js`:
   HandLandmarker on every camera frame, PoseLandmarker lite on every 3rd frame, VIDEO mode, GPU
   delegate; files in `app/static/vendor/mediapipe/`, fetched once by
   `scripts/fetch_mediapipe_web.sh`) and draws the skeleton itself, so it follows the fingers
   without a server round trip. Hands are put on the signer's side by the nearest pose wrist
   (like Holistic). Only the landmarks go to the server (`{"type": "kp"}`, `sign.browser_kp_fps:
   20` per second, converted to the 54-point layout by `keypoints_from_browser`); no JPEG frames.
   **Fallback** (models missing or failing, software-only WebGL, a median detect time > 80 ms on
   frames 31-60, loading > 20 s, or full-rate recognition switched off): small JPEG frames
   (`sign.overlay_width: 480`) at ~20 fps; Python MediaPipe runs only on the newest frame and
   the server draws the overlay (it also runs while the browser models load). A small note says
   so; the fps is shown in the corner in both modes. Either stream drives the same **recording
   state machine** (`app/sign_session.py`): recording starts when a wrist is above its elbow for
   5 frames, and stops when the hands drop (0.8 s), stay still (1 s) or after 8 s. The browser
   landmarks are NEVER recognised (the model was trained on Holistic keypoints): if the
   full-rate upload fails in browser mode, the word is reported as failed ("please sign again")
   instead of the low-fps fallback, and the server waits up to `full_rate_timeout_browser_s` (30 s)
   instead of 10 s. The server sends `Content-Security-Policy: connect-src 'self'`, which blocks
   the MediaPipe JS bundle's built-in usage logger (nothing leaves the laptop).
2. **Full-frame-rate recording** (`sign.full_rate: true`): the browser records the camera
   at its full frame rate (30 fps) with MediaRecorder (webm, VP8). A webm file can only be
   read from its start, so a new recorder starts every 5 s and the two newest are kept
   (a rolling buffer); the recorder covering a word in progress is never stopped.

When the state machine ends a word, the server sends its time range (browser clock). The
browser uploads the recorder's file with the range `[t0 − pad_before_s, t1 + pad_after_s]`
(0 s / 0.3 s) to `/api/recognize_segment`. The server runs MediaPipe on **every frame** of
that range (`src/infer.py → extract_parallel`, same settings as the training extraction),
resamples to 30 fps, preprocesses exactly like training and decodes with beam search.
- **3 MediaPipe threads** (`sign.mediapipe_workers`): the range is split in 3 parts, each
  with its own fresh tracker that starts 0.35 s early (warm-up frames are thrown away).
  About 2.5× faster than one tracker.
- While a word is processed, the overlay MediaPipe and Whisper partials pause (CPU).
- **Deadline** `sign.full_rate_timeout_s: 10`: if the CPU is too busy, the server stops and
  the browser falls back to the low-fps keypoints of that word (the old path). Any upload
  error falls back the same way. `full_rate: false` (or the settings toggle) = old path only.

Why: with a busy CPU the overlay stream gets only ~6-14 frames per word, while the model was
trained on 30 fps clips; see [RESULTS.md](RESULTS.md#4b-full-frame-rate-live-recognition-2026-12-17).

### Vocabulary mode (optional, `app/vocab.py`)
Off by default; switched on in the settings panel ("Restrict to vocabulary"). The beam
search returns its 10 best guesses (`src/utils/metrics.beam_search_nbest`); the list word
with the smallest edit distance to any guess wins (ties: the more likely guess). The app
shows the list word with a "Vocabulary mode" label and the raw prediction next to it. The
list is `configs/demo_vocab.txt`, editable in the settings panel. It is a demo aid, never
reported as accuracy.

### Uploaded videos (`/api/upload_video`)
mp4 / webm / mov, up to 60 s and 200 MB (`upload:` in the config). A background job runs
MediaPipe on every frame (3 threads, progress polled by the page), cuts the video into words
with the same state machine (`segment_frames`; the whole video if the hands never go above
the elbows), and recognises each word. The page shows the video with the keypoint overlay
(a WebM copy if Chrome cannot play the file), adds each word to the chat as
"Signer (video)", speaks them, and offers a .txt download. Errors: wrong format, no hands,
too long, too large. Uploaded files stay in `data/cache/uploads/` (the 10 newest; never in git).

### Model choices, webcam (2026-12-18)
- Default since 2026-12-18 03:45: `isign` = `models/demo_model_isign.pt` (fine-tune epoch 30,
  LM α 0.3 β 2, no TTA); `base` = epoch 84 (LM α 0.7 β 2). Each model's note:
  `models/<checkpoint name>_source.txt` (shown as `model_source` in /api/health).
- `configs/demo.yaml → model.choices`: every model whose checkpoint exists is loaded at start
  (MLP-BiLSTM, ~7 MB each); Settings → Sign model / `POST /api/model` switches the active one
  for the whole server. Each choice has its own decoding options: character LM file +
  `lm_alpha` / `lm_beta` (spelling correction by shallow fusion, `src/utils/char_lm.py`) and
  `tta_speeds` (test-time augmentation, `src/infer.model_log_probs`). A missing LM file only
  switches the LM off.
- The page asks the webcam for 1280x720 at 30 fps (`ideal`, so the browser picks the closest;
  640x480 and "any" as fallbacks) and reports the real size to the server log and
  `/api/health → camera`.

### Speech side and extras
- **Speech** (`app/speech.py`): webrtcvad (fallbacks: silero, energy) cuts the audio
  into phrases (0.8 s of silence ends one); faster-whisper base int8 transcribes them
  (English and Hindi auto-detect; Hindi not yet verified). Partial captions every 1.5 s.
- **Speech output**: the browser voice (speechSynthesis), or the server's offline pyttsx3
  voice if the browser has none.
- Extras, each with a flag in `configs/demo.yaml → features`: letter reveal, "Did you
  mean …?" name correction (`data/names.txt`), quick phrases, tracking-quality meter,
  transcript download, settings panel, vocabulary mode, video upload. Backup page `/clips`
  plays test-set videos through the same pipeline.
- **Screen layout** (`app/static/index.html`): left = green **Signer (ISL)** panel (camera,
  recognised words, Speak again, status Waiting / Recording / Recognising), middle = the
  conversation (signer bubbles left/green, speaker bubbles right/blue), right = blue
  **Speaker (voice)** panel (live captions, status Listening / Transcribing). The bottom bar
  ("Speaker says:") only ever shows the speaker's words.
- **Alphabet page** `/alphabet` (`app/alphabet.py`, `/api/alphabet`): one example per letter
  from the official ISL-FS letter annotations + our keypoints (hands + arms only), drawn on a
  canvas as a looping skeleton; cached in `data/cache/alphabet/`.
- Everything runs **offline** on the laptop CPU (`scripts/test_offline.sh`).
