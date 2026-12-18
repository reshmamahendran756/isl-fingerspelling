#!/usr/bin/env bash
# Signer-independent evaluation on the LAPTOP (ISL-FS only, seed 0), in the background.
#
#   bash scripts/run_signer_folds.sh            # start (or resume: same command again)
#   bash scripts/run_signer_folds.sh stop
#   SKIP_FRAMELOSS=1 bash scripts/run_signer_folds.sh   # only the base variant
#   (stop at any time; the same start command resumes from the last finished epoch)
#
# Order: fold 3 first (= official_signer, the split of the published number), then 1, 2;
# base config (= the epoch-84 model's settings) first, then + frame loss 0.3; then the
# evaluation table (tools/eval_signer_folds.py). Every epoch writes last.pt; finished runs
# are skipped and unfinished ones resume (src.run_experiments passes --resume).
# Log: logs/signer_folds.log   Pid: logs/signer_folds.pid
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PIDFILE=logs/signer_folds.pid
if [ "${1:-}" = "stop" ]; then
  [ -f "$PIDFILE" ] && kill -- -"$(cat "$PIDFILE")" 2>/dev/null && echo "stopped" || echo "not running"
  rm -f "$PIDFILE"; exit 0
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDFILE")); log: logs/signer_folds.log"; exit 1
fi
for f in 1 2 3; do
  [ -f "data/lm/char_lm_all_signer_independent_fold$f.json" ] || \
    .venv/bin/python -m tools.build_char_lm --split "signer_independent_fold$f"
done
FOLDS="signer_independent_fold3 signer_independent_fold1 signer_independent_fold2"
CONFIGS="configs/baseline_mlp_laptop.yaml"
[ -n "${SKIP_FRAMELOSS:-}" ] || CONFIGS="$CONFIGS configs/baseline_mlp_frameloss_laptop.yaml"
OMP_NUM_THREADS=2 nohup setsid bash -c "
  set -e
  echo \"=== \$(date '+%F %T') start\"
  for cfg in $CONFIGS; do
    .venv/bin/python -u -m src.run_experiments --config \$cfg --splits $FOLDS --seeds 0 \
        --threads 2
  done
  .venv/bin/python -u -m tools.eval_signer_folds --where laptop
  echo \"=== \$(date '+%F %T') finished\"" >> logs/signer_folds.log 2>&1 &
echo $! > "$PIDFILE"
echo "started (pid $!); log: logs/signer_folds.log"
