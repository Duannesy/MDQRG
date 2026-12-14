#!/usr/bin/env bash
# Start a queue that survives the SSH session.
#   bash scripts/start_queue.sh rmof_ssim ablation_ours
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p logs
setsid nohup bash joint_training/scripts/queue.sh "$@" > "logs/queue_$(date +%m%d_%H%M)${QUEUE_TAG:-}.log" 2>&1 < /dev/null &
echo "queue started: $* (log: logs/queue_$(date +%m%d_%H%M)${QUEUE_TAG:-}.log)"
