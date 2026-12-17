#!/usr/bin/env bash
# Install the git hooks in scripts/hooks/ (run once after cloning):
#   bash scripts/install_hooks.sh
# It points git at scripts/hooks/, so hook updates arrive with `git pull` (no copying).
# Undo: git config --unset core.hooksPath
set -euo pipefail
cd "$(dirname "$0")/.."
chmod +x scripts/hooks/*
git config core.hooksPath scripts/hooks
echo "Installed: git now runs scripts/hooks/pre-commit before every commit."
