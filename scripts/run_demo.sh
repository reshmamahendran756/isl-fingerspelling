#!/usr/bin/env bash
# Start the two-way ISL demo with one command (runs in the background, survives closing
# the terminal). Log: logs/demo_server.log
#
#   bash scripts/run_demo.sh            # start (or restart) the server
#   bash scripts/run_demo.sh stop       # stop it
#   bash scripts/run_demo.sh fg         # run in the foreground (Ctrl+C stops)
set -euo pipefail
cd "$(dirname "$0")/.."                         # repo root
mkdir -p logs
PIDFILE=logs/demo_server.pid
PORT=$(.venv/bin/python -c "import yaml;print(yaml.safe_load(open('configs/demo.yaml'))['server']['port'])")

stop() {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")"; sleep 2
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null && kill -9 "$(cat "$PIDFILE")" || true
    echo "stopped old server"
  fi
  rm -f "$PIDFILE"
}

case "${1:-start}" in
  stop) stop; exit 0 ;;
  fg)   stop; exec .venv/bin/python -u -m app.server ;;
esac

stop
# HF_HUB_OFFLINE: never try to download models at run time (everything is in models/)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup .venv/bin/python -u -m app.server >> logs/demo_server.log 2>&1 &
echo $! > "$PIDFILE"
echo "starting (pid $!) ... log: logs/demo_server.log"
for i in $(seq 1 90); do
  if curl -s "http://127.0.0.1:$PORT/api/health" > /dev/null 2>&1; then
    echo ""
    echo "  Demo is running:   http://localhost:$PORT        (open in Chrome)"
    echo "  Backup page:       http://localhost:$PORT/clips"
    echo "  Stop:              bash scripts/run_demo.sh stop"
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "server exited – last lines of logs/demo_server.log:"; tail -20 logs/demo_server.log; exit 1
  fi
  sleep 1
done
echo "server did not answer within 90 s – see logs/demo_server.log"; exit 1
