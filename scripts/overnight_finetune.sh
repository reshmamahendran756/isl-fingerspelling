#!/usr/bin/env bash
# Overnight 2026-12-18: fine-tune the demo model on ISL-FS + iSign in the background.
# 2 torch threads (fastest on this laptop: logs/OVERNIGHT_LOG.md), hard stop at DEADLINE
# (between epochs; best.pt is then tested), --resume after a crash, at most 3 attempts.
#   nohup bash scripts/overnight_finetune.sh "2026-12-18 05:30" > logs/finetune_isign.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
DEADLINE=$(date -d "${1:-05:30}" +%s)
for attempt in 1 2 3; do
  echo "=== attempt $attempt $(date '+%F %T') (deadline $(date -d @"$DEADLINE" '+%F %T'))"
  OMP_NUM_THREADS=2 .venv/bin/python -u -m src.train --config configs/finetune_isign.yaml \
    --split standard --seed 0 --threads 2 --deadline "$DEADLINE" --finish-at-deadline --resume
  code=$?
  [ -f results/runs/finetune_isign/standard/seed0/metrics.json ] && { echo "=== finished"; exit 0; }
  echo "=== exit code $code"
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "=== deadline passed"; exit 1; }
  sleep 10
done
echo "=== failed 3 times"; exit 1
