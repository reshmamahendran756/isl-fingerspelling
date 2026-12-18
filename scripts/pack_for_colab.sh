#!/usr/bin/env bash
# Pack what Colab / Kaggle needs into colab_upload/ (not in git). Upload the three files to
# Google Drive, folder MyDrive/isl-fingerspelling/ (Colab), or as ONE private Kaggle
# dataset (Kaggle; see notebooks/train_kaggle.ipynb).
#
#   bash scripts/pack_for_colab.sh
#
#   isl.bundle             the whole git repo in one file (commit hashes are kept, so
#                          every run still logs the exact code version). COMMIT FIRST.
#   isl_fs_data.tgz        our MediaPipe keypoints (~80 MB) + the ISL-FS text annotations,
#                          including the official files the training uses (updated
#                          transcripts, signer split, letter annotations) and the
#                          character LMs (data/lm/char_lm_all*.json; signer folds). No videos.
#                          ISL-FS is CC BY-NC 4.0: keep this PRIVATE, never share it publicly.
#   handreader.tgz         the HandReader code (Apache-2.0) at the tested commit, so the
#                          notebook needs no internet.
#   isign_data.tgz         OPTIONAL, only for configs/train_both.yaml: our iSign keypoints
#                          (data/keypoints/isign_fs), the clip manifest and the two automatic
#                          segment lists. iSign is CC BY-NC-SA 4.0: keep it PRIVATE too.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "WARNING: uncommitted changes; they are NOT in the bundle. Commit first."
fi
for f in data/raw/isl_fs_official/fingerspelling_annotations_updated.csv \
         data/raw/isl_fs_official/signer_split.csv data/raw/isl_fs_official/letter_annotations.json; do
  [ -f "$f" ] || { echo "missing $f: run  python -m src.data.download --official-only"; exit 1; }
done
for f in 1 2 3; do   # spelling LMs of the signer folds (tools/eval_signer_folds.py)
  [ -f "data/lm/char_lm_all_signer_independent_fold$f.json" ] || \
    .venv/bin/python -m tools.build_char_lm --split "signer_independent_fold$f"
done
mkdir -p colab_upload
rm -f colab_upload/isl_fs_keypoints.tgz          # old name (before 2026-12-15)
git bundle create colab_upload/isl.bundle --all
tar -czf colab_upload/isl_fs_data.tgz data/keypoints/isl_fs \
    data/raw/isl_fs/fingerspelling_annotations.csv data/raw/isl_fs/split_info.csv \
    data/raw/isl_fs_official/fingerspelling_annotations_updated.csv \
    data/raw/isl_fs_official/fingerspelling_annotations.csv \
    data/raw/isl_fs_official/split_info.csv data/raw/isl_fs_official/signer_split.csv \
    data/raw/isl_fs_official/letter_annotations.json \
    data/lm/char_lm_all_signer_independent_fold1.json data/lm/char_lm_all_signer_independent_fold2.json \
    data/lm/char_lm_all_signer_independent_fold3.json data/lm/char_lm_all.json
if [ -d baselines/HandReader ]; then
  [ "$(git -C baselines/HandReader rev-parse --short HEAD)" = "77d390d" ] || \
    echo "WARNING: baselines/HandReader is not at commit 77d390d"
  tar -czf colab_upload/handreader.tgz --exclude=__pycache__ --exclude=.git baselines/HandReader
else
  echo "baselines/HandReader not found: HandReader-KP will not run (see README)"
fi
if [ -d data/keypoints/isign_fs ]; then
  n=$(find data/keypoints/isign_fs -name '*.npz' ! -name '*.tmp.npz' -size +0 | wc -l)
  [ "$n" -eq 7682 ] || echo "WARNING: only $n of 7,682 iSign keypoint files are non-empty (extraction not finished? 0-byte files: delete, run it again)"
  tar -czf colab_upload/isign_data.tgz data/keypoints/isign_fs data/raw/isign_fs/manifest.csv \
      data/raw/isl_fs_official/automatic_segments_detection.csv \
      data/raw/isl_fs_official/automatic_segments_sliding_window.csv
else
  echo "data/keypoints/isign_fs not found: isign_data.tgz skipped (only needed for train_both)"
fi
ls -lh colab_upload/
echo "commit in bundle: $(git rev-parse --short HEAD)"
