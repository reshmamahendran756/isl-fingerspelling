# Dataset

## Licence first
ISL-FS is licensed **CC BY-NC 4.0**: non-commercial research use only. Videos, keypoints,
caches and trained weights (all derived from it) are **never committed** to this repo. See
[DATA_LICENSE.md](../DATA_LICENSE.md).

## Sources
| What | Where | In git? |
|---|---|---|
| ISL-FS videos + original annotations (1.8 GB) | Hugging Face `salik2610/ISL-Fingerspelling` ([project page](https://kirandevraj.github.io/ISL-Fingerspelling/)) | no → `data/raw/isl_fs/` |
| Official CSV/JSON: updated transcripts, signer split, letter boundaries (ISL-FS-Dense) | Hugging Face `kirandevraj/ISL-Fingerspelling` | no → `data/raw/isl_fs_official/` |
| MediaPipe keypoints we extract | `python -m src.data.extract_keypoints` | no → `data/keypoints/isl_fs/` |
| Our split definitions + signer ids | `python -m src.data.make_splits` | **yes** → `data/splits/` |
| Name list for "Did you mean …?" (hand-written, not from ISL-FS) | `data/names.txt` | **yes** |
| Our real-world test set (10-20 ordinary signers, planned) | recorded by us, with consent | no → `data/realworld/` (TEST ONLY) |

Download: `python -m src.data.download` (videos + official files) or
`python -m src.data.download --official-only` (CSV/JSON only).

## ISL-FS in numbers (`results/dataset_summary/summary.md`)
- 1,308 segments from 499 source YouTube videos, 70.85 minutes in total.
- 13,724 letters; 10.49 ± 3.76 letters per segment; 3.25 ± 1.41 s per segment.
- 3 signers (news interpreters). Official split: 1,104 train / 204 test, by source video
  (no source video in both).
- Signing speed: 3.39 ± 0.71 letters per second. Most frequent letter: a (17.5%).

## Cleaning decisions (2026-12-14 / 15)
- **Transcripts:** the authors' **updated** file (`fingerspelling_annotations_updated.csv`) is
  used; 164 of the 1,308 transcripts differ from the original
  (`results/official_dataset/changed_transcripts.csv`).
- **Text:** lowercase, strip, collapse double spaces, keep only a-z and space. 47 segments
  contain other characters (`.`, `-`, digits, brackets; `results/dataset_summary/summary.md`).
- **Digits:** the 11 segments whose text contains digits are **dropped** from every split
  (`results/dataset_summary/dropped_digits.txt`). 1,297 segments remain.

## Signer labels
- The **official** signer ids (`signer_00`, `signer_01`, `signer_02`) are used everywhere:
  `data/splits/signer_labels.csv`.
- Before the official ids were found, we labelled signers by face clustering
  (`src/signers/`, `tools/label_signers.py`). It agreed with the official ids on **1,288 of
  1,297** used segments (99.3%; `results/official_dataset/summary.md`). Those labels are kept
  for the record only (`data/splits/signer_labels_clustering.csv`). Face crops and
  embeddings stay local (`data/cache/signer_faces/`, never in git).

## Splits (`data/splits/*.json`, made by `python -m src.data.make_splits`)
Validation = about 10% of the training videos, split **by source video** (no video in two sets).

| Split | Train | Val | Test | What it measures |
|---|---|---|---|---|
| `standard` | 994 | 101 | 202 | official ISL-FS split by video. **The same 3 signers are in train and test.** |
| `signer_independent_fold1` | 675 | 84 | 538 | test signer = signer_00 (leave-one-signer-out) |
| `signer_independent_fold2` | 910 | 124 | 263 | test signer = signer_01 |
| `signer_independent_fold3` | 712 | 89 | 496 | test signer = signer_02 |
| `official_signer` | 712 | 89 | 496 | the authors' signer split: **same segments as fold 3**, run once, reported under both names |
| `realworld` | all ISL-FS | – | our recordings | new, ordinary signers (planned; test only) |

Signer-independent results are the mean over the 3 folds. The training code **asserts**
that no test signer and no test video appears in training, and refuses `data/realworld/`
for anything but testing (`src/train.py → leak_check`, tested in `tests/test_phase4.py`).

## Keypoint quality (`results/keypoints/summary.md`, all 127,348 frames)
- At least one hand missing in 6.28% of frames (right 4.82%, left 1.63%).
- Hands closest (< 0.1 shoulder widths): a hand is missing in 21.97% of frames, vs 3.49%
  when clearly apart.
- 96.4% of gaps are ≤ 5 frames, so short-gap interpolation fills most of them.
- Per signer: signer_00 8.13%, signer_01 3.96%, signer_02 5.32% of frames with a hand missing.
