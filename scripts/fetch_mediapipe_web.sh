#!/usr/bin/env bash
# Download MediaPipe Tasks for JavaScript (browser hand + pose landmarks for the webcam
# overlay) into app/static/vendor/mediapipe/, so the demo runs OFFLINE (no CDN at run time).
# Run once, with internet:
#
#   bash scripts/fetch_mediapipe_web.sh
#
# What and why: the overlay is drawn in the browser (smooth, no lag). Recognition does NOT
# use these models: it still runs Python MediaPipe Holistic 0.10.21 on the server.
# Licence: Apache-2.0 (Google); LICENSE + NOTICE are copied next to the files.
# Pinned versions + checksums (SHA256SUMS in the same folder); a wrong file stops the script.
# The files (~29 MB) are NOT in git (.gitignore); without them the app falls back to the
# server-drawn overlay and says so on screen.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=1.4.0
OUT=app/static/vendor/mediapipe
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# 1. the npm package (JS bundle + wasm), checked with the registry's sha512 integrity value
curl -sfL --max-time 300 -o "$TMP/tv.tgz" \
  "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-$VERSION.tgz"
want="XWynWyK9Zv9b7EjFt9gIRLe9GYUubpi0r7y8Tsr/4uoharaPxG1SpntU8l0XT47QenylzuvXnjQBzgnuAamc/g=="
got=$(openssl dgst -sha512 -binary "$TMP/tv.tgz" | base64 -w0)
[ "$got" = "$want" ] || { echo "tasks-vision $VERSION: integrity check FAILED"; exit 1; }
mkdir -p "$TMP/pkg" && tar -xzf "$TMP/tv.tgz" -C "$TMP/pkg"
mkdir -p "$OUT/wasm"
cp "$TMP/pkg/package/vision_bundle.mjs" "$TMP/pkg/package/LICENSE" "$TMP/pkg/package/NOTICE" "$OUT/"
cp "$TMP/pkg/package/wasm/vision_wasm_internal.js" "$TMP/pkg/package/wasm/vision_wasm_internal.wasm" "$OUT/wasm/"

# 2. the two models (float16, version 1)
M=https://storage.googleapis.com/mediapipe-models
curl -sfL --max-time 300 -o "$OUT/hand_landmarker.task" "$M/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
curl -sfL --max-time 300 -o "$OUT/pose_landmarker_lite.task" "$M/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

# 3. every file must match the pinned checksums
(cd "$OUT" && sha256sum -c SHA256SUMS)
echo "$VERSION" > "$OUT/VERSION"
du -sh "$OUT"
