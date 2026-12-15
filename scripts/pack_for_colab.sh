#!/usr/bin/env bash
# Pack what Colab / Kaggle needs into colab_upload/ (not in git). Upload the two files to
# Google Drive, folder MyDrive/isl-fingerspelling/ (or as a Kaggle dataset).
#
#   bash scripts/pack_for_colab.sh
#
#   isl.bundle             the whole git repo in one file (commit hashes are kept, so
#                          every run still logs the exact code version). COMMIT FIRST.
#   isl_fs_keypoints.tgz   our MediaPipe keypoints (~80 MB) + the ISL-FS text annotations.
#                          No videos. ISL-FS is CC BY-NC 4.0: keep this in your private
#                          Drive, do not share it publicly.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "WARNING: uncommitted changes; they are NOT in the bundle. Commit first."
fi
mkdir -p colab_upload
git bundle create colab_upload/isl.bundle --all
tar -czf colab_upload/isl_fs_keypoints.tgz data/keypoints/isl_fs data/raw/isl_fs/fingerspelling_annotations.csv
ls -lh colab_upload/
echo "commit in bundle: $(git rev-parse --short HEAD)"
