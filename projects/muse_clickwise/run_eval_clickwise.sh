#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
python3 -B "$SCRIPT_DIR/eval_clickwise_judge.py" \
  --chat-template "$REPO_ROOT/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" \
  "$@"
