#!/usr/bin/env bash
# Run the end-to-end tests with NO network at all: a private network namespace that only
# has the loopback device (no root needed: `unshare -r` maps us to root inside it only).
# A separate server is started inside, on port 8765, so the normal demo keeps running.
set -euo pipefail
cd "$(dirname "$0")/.."
exec unshare -rn bash -c '
  ip link set lo up
  if curl -s --max-time 3 https://huggingface.co > /dev/null; then echo "network still reachable?!"; exit 1; fi
  echo "network: none (only loopback)"
  DEMO_PORT=8765 HF_HUB_OFFLINE=0 .venv/bin/python -m pytest tests/test_demo_e2e.py -v "$@"
' bash "$@"
