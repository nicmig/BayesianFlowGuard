#!/usr/bin/env bash
# Launch cnt_data_xunet.py training in the background, detached from the SSH
# session (survives disconnect). Usage:
#
#   ./launch_training.sh bayesian_flow_networks/configs/xunet/mnist_xunet.yaml
#
# Logs go to outputs/logs/<config-name>_<timestamp>.log, the PID to
# outputs/logs/<config-name>_<timestamp>.pid.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <path-to-config.yaml>" >&2
    exit 1
fi

CONFIG="$1"
if [ ! -f "$CONFIG" ]; then
    echo "config not found: $CONFIG" >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NAME="$(basename "$CONFIG" .yaml)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="outputs/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/${NAME}_${STAMP}.log"
PID_FILE="$LOG_DIR/${NAME}_${STAMP}.pid"

setsid nohup venv/bin/python bayesian_flow_networks/examples/cnt_data.py \
    --config "$CONFIG" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PID_FILE"

echo "training started (PID $PID)"
echo "  config:   $CONFIG"
echo "  log:      $LOG"
echo "  pid file: $PID_FILE"
echo
echo "follow the log with:   tail -f $LOG"
echo "stop training with:    kill $PID"
