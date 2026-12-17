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
| iSign: extra weakly labelled fingerspelling clips (7,682 of 127,237 clips, 4.59 GB) | Hugging Face `Exploration-Lab/iSign` (gated: accept terms + `hf auth login`), **CC BY-NC-SA 4.0** | no → `data/raw/isign_fs/` |
| Which iSign clips hold fingerspelling (automatic segments) | Hugging Face `kirandevraj/ISL-Fingerspelling` (`automatic_segments_*.csv`) | no → `data/raw/isl_fs_official/` |
| MediaPipe keypoints we extract | `python -m src.data.extract_keypoints` | no → `data/keypoints/isl_fs/` |
| Our split definitions + signer ids | `python -m src.data.make_splits` | **yes** → `data/splits/` |
| Name list for "Did you mean …?" (hand-written, not from ISL-FS) | `data/names.txt` | **yes** |
| Our real-world test set (10-20 ordinary signers, planned) | recorded by us, with consent | no → `data/realworld/` (TEST ONLY) |

Download: `python -m src.data.download` (videos + official files) or
`python -m src.data.download --official-only` (CSV/JSON only).

## iSign extra clips (downloaded 2026-12-17)
**Why.** ISL-FS has only 1,308 labelled segments. The ISL-FS authors found ~11,700 more
fingerspelling segments automatically inside the iSign corpus (Joshi et al., ACL Findings
2024), with a word label only (no letter timing): 79% / 71% exact in their manual check.
We use them as extra, weakly labelled training data. **Training with them is not started.**

**Licence: CC BY-NC-SA 4.0** (non-commercial, attribution, **share-alike**). Share-alike
means anything we publish that is derived from iSign (keypoints, weights trained with these
clips) must be shared under the same CC BY-NC-SA 4.0 licence. We do not publish the clips.

**What was downloaded** (`data/raw/isign_fs/`, git-ignored):
- `meta/`: the 3 iSign CSVs (`iSign_v1.1.csv` 127,237 clips with sentence text,
  `word-presence-…`, `word-description-…`), ~10 MB.
- `videos/`: only the clips we keep, read straight out of the remote 58 GB video zip with
  HTTP range requests (`tools/isign_fetch_clips.py`); the zip is never joined or extracted,
  the 170 GB pose files are not downloaded.
- `manifest.csv` (`python -m tools.isign_fs_manifest`): one row per needed clip, its
  source video, per-split leak flags and `exclude`.

**Numbers** (`results/isign_fs/manifest_summary.json`, `results/isign_fs/fetch_test.md`):
| | |
|---|---|
| Clips with automatic fingerspelling segments | 9,584 (detection 6,589, sliding window 6,347, both 3,352); all 9,584 ids exist in `iSign_v1.1.csv` |
| Source YouTube videos | 2,905; **397 of them are ISL-FS videos** (of 499) |
| Excluded by the video leak check | 1,902 clips (every one of the 397 videos is in val/test of some split) |
| **Kept** | **7,682 clips**, 2,508 videos, 5,721 detection + 5,401 sliding-window segments, **4.59 GB** |
| Downloaded (2026-12-17, 14:16-15:49) | **7,682 / 7,682 clips, 4.64 GB on disk, all CRC-checked**, 0 unreadable by OpenCV |
| Video format (`results/isign_fs/video_stats.json`) | 6,739 at 300×300 px, 908 ≥ 600 px high (~650×720), 35 other; 29.97 fps (5,410), 25 fps (1,969), 29/30 fps (303) |
| Duration | 21.94 h in total; 10.3 s mean per clip (1.3-47.3 s) |

88% of the clips are 300×300 px, much smaller than ISL-FS (~950×1040), so hand keypoints may
be less reliable. Mixed frame rates (25 and 29.97 fps) must be handled when the segment
times (`start_sec`/`end_sec`) are turned into frames. Pose files: not downloaded (we extract
our own MediaPipe keypoints).

**Check (2026-12-17):** 7,682 / 7,682 clips present; every clip opens in OpenCV and its first
and last frames decode (none to re-fetch).

**Keypoints** (`python -m src.data.extract_keypoints --source isign` -> `data/keypoints/isign_fs/`,
log `logs/isign_keypoints.log`): same MediaPipe Holistic settings (0.10.21, model complexity 1,
tracking mode) and the same 54 points / NaN + mask format as ISL-FS. Only the automatic
fingerspelling segments are processed, each widened by 1 s on both sides (boundary errors) and
merged when they overlap: ~7.3 h of video instead of the full 21.9 h (~6.5 h of CPU instead of
~13 h+). The tracker restarts at every window, like a fresh ISL-FS segment video. Extra fields
per file: `frame_idx` (original frame number of each row; use it with `fps` to cut a segment
`start_sec`/`end_sec`), `windows` (start/end s), `source = "isign"`. Text and signer are not
stored in the file (a clip can hold several words; signers come from face clustering).
`--full-clips` processes every frame instead.

**Extraction finished (2026-12-18, 00:13)**: 7,682 clip files, 0 failed. 19 files left empty by
a power cut on 2026-12-17 were deleted and extracted again (19/19 in 44 s). All 9,156 usable
segments (7,680 clips; `results/isign_fs/segments_summary.json`) have keypoints.

**Keypoint quality** (`python -m tools.isign_keypoint_quality` → `results/isign_fs/keypoint_quality.md`,
frames inside the segments only): a hand is missing in 7.65 % of the frames of the 300x300 px
clips, 8.81 % of the larger ones and 6.28 % for ISL-FS. **Quality filter for training**
(`data.isign_max_missing_pct: 40`, `isign_missing_kind: any`): a segment is dropped if one of
the two hands is missing in more than 40 % of its frames. 99.5 % of ISL-FS videos would pass
this filter, so it only removes clips worse than nearly all of ISL-FS. Training set
(`configs/finetune_isign.yaml`): 252 of 9,156 segments dropped, **8,904 kept**.

**Leak check, part 1: source video** (`tools/isign_fs_manifest.py`). A clip is excluded
if its source video is in val or test of ANY split file (`data/splits/*.json`). This is
stricter than a time-range check: every time range of such a video is dropped.
Flagged per split: standard 167 (all from val; 0 from test), official_signer and fold 3
870, fold 1 762, fold 2 665.

**Leak check, part 2: signer (planned, decided 2026-12-17, not yet done).** iSign shows the
same news interpreters, so the video check is not enough for the signer-independent splits:
- label every kept clip by signer with face clustering (`tools/label_signers.py`), match
  the clusters to signer_00/01/02 with our ISL-FS face embeddings; a cluster that matches
  none is a NEW signer (report how many signers and clips);
- `standard` may use all kept clips; folds 1-3 and `official_signer` drop the clips of the
  fold's test signer, and drop every clip whose signer label is unsure;
- a leak check fails if any training clip has the test signer.

**Training on both datasets (code ready 2026-12-17, not trained):** `data.use_isign: true`
(`configs/train_both.yaml`) adds the iSign segments to the TRAIN set of split `standard`;
validation and test stay ISL-FS only. The signer folds and `official_signer` stop with an
error until the signer labels above exist. One iSign segment = one row of the detection or
sliding-window list. Label: detection → `matched_word` (the word from the sentence
transcript; "Name (initials:ab)" → "ab"), sliding window → `word`; never the detector's own
`transcription` (a model guess). Same `clean_text`, digit segments dropped. A segment found by
both methods (same clip, same text, overlapping times) is kept once (detection). Frames: the
rows of the clip's keypoint file whose time `frame_idx / fps` is inside start..end; then the
same preprocessing as ISL-FS, cached in `data/cache/preprocessed/isign_fs_<fingerprint>.npz`.
Counts (`python -m src.data.isign` → `results/isign_fs/segments_summary.json`): 15,312 segments in the two lists → 11,122 in kept clips → 3 with
digits dropped → 1,963 duplicates dropped → **9,156 segments from 7,680 clips**. Weight in the
loss: `data.isign_weight` (0.5). A 0-byte keypoint file counts as missing: the power cut on
2026-12-17 left 19 such files (delete them and run the extraction again after it finishes).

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
