# Data licence

This repository has **two** licences:

| What | Licence |
|---|---|
| Our source code (`src/`, `app/`, `tools/`, `scripts/`, `tests/`, `configs/`, notebooks) | **MIT** ([LICENSE](LICENSE)) |
| The ISL-FS dataset and **everything derived from it** | **CC BY-NC 4.0** (non-commercial research use only) |
| The iSign clips (`data/raw/isign_fs/`) and **everything derived from them** | **CC BY-NC-SA 4.0** (non-commercial, **share-alike**: derived material we publish must use the same licence) |

## What counts as "derived from ISL-FS"
- the videos and annotations (`data/raw/`)
- MediaPipe keypoints extracted from the videos (`data/keypoints/`, `data/cache/`)
- **trained model weights** (`checkpoints/`, `models/*.pt`): they were learned from ISL-FS
- frames, screenshots, overlay videos or face crops of the ISL-FS interpreters
- predictions and transcripts of ISL-FS clips

These may only be used for **non-commercial research**, with attribution to the ISL-FS
authors ([project page](https://kirandevraj.github.io/ISL-Fingerspelling/), licence
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). The MIT licence of our
code does **not** make them usable commercially.

## What this repo does
- It does **not** redistribute ISL-FS videos, keypoints, frames with faces or trained weights.
  `.gitignore`, the pre-commit hook (`scripts/hooks/pre-commit`) and
  `scripts/safety_check.sh` keep them out of git.
- It **does** include small derived research records needed for reproducibility: split
  definitions and signer ids (`data/splits/`), and aggregate statistics, plots of keypoint
  skeletons and result tables (`results/`), all for non-commercial research use with
  attribution, under the same CC BY-NC 4.0 terms.
- Get the data yourself from Hugging Face (see [docs/DATASET.md](docs/DATASET.md)).

## Our own real-world recordings (`data/realworld/`)
Recorded from volunteers with their consent, for **testing only**. They are never
committed or shared, and contain faces: they stay on the authors' machines.

## Third-party models
- MediaPipe (Apache 2.0), Whisper / faster-whisper (MIT) model weights are downloaded at
  run time and not committed.
- **MediaPipe Tasks for JavaScript** (`@mediapipe/tasks-vision` 1.4.0: JS bundle + wasm) and
  the `hand_landmarker.task` / `pose_landmarker_lite.task` models (float16, v1), used for the
  webcam overlay in the browser: **Apache License 2.0**, © Google. Downloaded once by
  `bash scripts/fetch_mediapipe_web.sh` (pinned versions, checksums in
  `app/static/vendor/mediapipe/SHA256SUMS`) into `app/static/vendor/mediapipe/`, together with
  their `LICENSE` and `NOTICE`; served locally, never from a CDN; not committed. The bundle has a
  built-in usage logger (to a Google server); the demo server's `Content-Security-Policy:
  connect-src 'self'` header blocks it, so nothing is sent.
- The optional insightface `buffalo_s` face model (signer clustering only) is for
  non-commercial research use only.
