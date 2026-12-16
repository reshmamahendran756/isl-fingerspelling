# PITCH.md – Two-way ISL Conversation

*Fingerspelled names to speech, speech to captions, for real-world service counters.*

## Problem
- At a bank, hospital, railway or police counter, a Deaf person and a clerk who does not
  sign must exchange **names, places and short answers**. Names have no sign of their own:
  they are **fingerspelled**, letter by letter.
- India has **very few certified ISL interpreters** for its Deaf population, so in practice
  there is usually nobody to help. *(Add a cited figure here before presenting: we do not
  quote a number we have not checked.)*
- ISL fingerspelling is hard for computers: most letters use **both hands**, and the hands
  touch or overlap. Earlier ISL fingerspelling data has only **3 news interpreters**, so
  models may not work for ordinary people.

## Solution
A laptop web app that runs **fully offline on the CPU** (tested with no network at all):
- **Signer → hearing person:** webcam → MediaPipe hand/body keypoints → our recogniser →
  text in the chat, spoken aloud. Recording starts by itself when the hands are raised and
  stops when they drop.
- **Hearing person → signer:** microphone → voice detection → Whisper speech-to-text →
  big high-contrast live captions (English; Hindi auto-detect wired in, not yet verified
  with real speech).
- Extras: "Did you mean …?" name correction (tap to accept), quick phrases, tracking-quality
  warning, transcript download, settings; a backup page with test videos.

## What is new (research side)
1. **Two-hand features:** wrist-to-wrist distance, 25 fingertip-to-fingertip distances and
   10 fingertip-to-other-hand distances per frame (37 numbers), because ISL letters are
   defined by how the two hands touch.
2. **Missing-hand handling:** hand-swap fix, short-gap interpolation, a learned "hand
   missing" token and hand-dropout augmentation. Motivation measured on ISL-FS (below).
3. **New-signer evaluation:** leave-one-signer-out folds on ISL-FS and a planned real-world
   test set of 10-20 ordinary signers (test only).
4. **A working two-way app** around the recogniser.

Status: (1)-(2) are implemented and unit-tested inside our two-hand Conformer; its full
training and the signer-independent results are **not done yet**. The demo currently runs
the **MLP-BiLSTM baseline**.

## Real numbers (all from our own runs, files in `results/`)
**Dataset (ISL-FS, `results/dataset_summary/`)**
- 1,308 segments, 70.85 minutes, 499 source videos, 3 signers, 13,724 letters.

**Why missing hands matter (`results/keypoints/summary.md`, all 127,348 frames)**
- At least one hand is missing in **6.28%** of frames (right hand 4.82%, left 1.63%).
- When the hands are closest (< 0.1 shoulder widths) a hand is missing in **21.97%** of
  frames, vs **3.49%** when clearly apart (0.5-0.75).
- 96.4% of gaps are ≤ 5 frames (so interpolation can fill them).

**Demo model: MLP-BiLSTM, standard split, laptop CPU, 1 seed** (a demo, not a paper
result: the paper needs 3 seeds and the signer-independent folds)
| Checkpoint | Test clips | Greedy CER | Beam CER | Letter accuracy (beam) | File |
|---|---|---|---|---|---|
| epoch 32 (start of the night) | 202 | 0.0651 | 0.0629 | 93.7% | `results/demo_model_eval/epoch32.json` |
| epoch 84 (final, early-stopped) | 202 | 0.0332 | 0.0332 | 96.7% | `results/runs/baseline_mlp_laptop/standard/seed0/metrics.json` |

146 of the 202 test names are recognised exactly (beam). The standard split mixes signers:
the test signers are also in training, so this is **not** a new-signer result.

**Live pipeline**
| What | Result | File |
|---|---|---|
| 10 test videos, MediaPipe run on the video file (final model) | beam CER 0.0364, 7/10 exact | `results/demo_infer/final/summary.json` |
| Frame-rate effect (20 test clips, MediaPipe on the frames a live processor would see) | beam CER 0.079 @ 30 fps, 0.083 @ 20 fps, 0.096 @ 10 fps | `results/demo_live_sim/final/summary.json` |
| Browser end-to-end (fake webcam = test video) | 3 clips: raebareli ✓, pragyan ✓, antigua → "antiggua" | `results/demo_tests/e2e_results.json` |
| Sign → text delay after the hands drop | 0.09-0.2 s (+0.8 s wait to detect the hands dropping) | same |
| Speech → final caption delay (6 s sentence, Whisper base) | 1.9-3.1 s after the speaker stops | same |
| Repeatability: one test clip looped for 5 min as the webcam (final model, CPU free) | 48/48 exactly right | `results/demo_tests/soak_final_sign_only.json` |
| Runs with no network | all browser tests pass inside a no-network namespace | `scripts/test_offline.sh` |

## Architecture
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

## Next steps
1. Train the two-hand Conformer (Kaggle GPU) and run the signer-independent folds (3 seeds).
2. Record the real-world test set (10-20 ordinary signers) and report CER on new signers.
3. Swap the demo model for the best signer-independent model; add a name lexicon / language
   model for decoding.
4. Test Hindi captions with real speakers; user study at a real service counter.

## Honest note
Live accuracy on **new signers** (people not in the training data) is our ongoing research.
The demo model was trained on 3 news interpreters only; with a new person in front of the
camera, errors are expected, and the "Did you mean …?" step and the backup clips page
exist for that reason.
