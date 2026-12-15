#!/usr/bin/env bash
# Start a long training job in the background, so it keeps running when the terminal
# is closed. Everything printed goes to a log file in logs/.
#
#   bash scripts/run_background.sh <name> <arguments for src.run_experiments>
#   e.g. bash scripts/run_background.sh baseline_mlp --config configs/baseline_mlp.yaml --threads 4
#
# Check progress:   tail -f logs/<name>.log          (Ctrl+C stops watching, not training)
#                   grep "=====" logs/<name>.log      (which runs are done)
# Stop it:          kill $(cat logs/<name>.pid)
# Continue later:   run the same command again (finished runs are skipped, others resume)
set -euo pipefail
cd "$(dirname "$0")/.."                       # repo root
name="$1"; shift
mkdir -p logs
if [ -f "logs/$name.pid" ] && kill -0 "$(cat "logs/$name.pid")" 2>/dev/null; then
  echo "already running (pid $(cat "logs/$name.pid")); see logs/$name.log"; exit 1
fi
source .venv/bin/activate
# -u = unbuffered output, so the log file is up to date
nohup python -u -m src.run_experiments "$@" >> "logs/$name.log" 2>&1 &
echo $! > "logs/$name.pid"
echo "started pid $! -> logs/$name.log"
