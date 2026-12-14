#!/usr/bin/env bash
# Run a single experiment, resuming from last.pth when the run is partial.
# Used instead of queue.sh when the sampling settings change mid-flight.
#   bash scripts/run_one.sh <exp> [num_workers]
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY=${PYTHON:-/root/miniconda3/bin/python}
EXP=$1
W=${2:-4}
METRIC_EVERY=${METRIC_EVERY:-10}
VAL_EVERY=${VAL_EVERY:-10}
EPOCHS=${EPOCHS:-2000}
STOP=${STOP_EPOCH:-0}

if [ -f "logs/${EXP}.done" ]; then
  echo "[run_one] ${EXP} already done, exiting"
  exit 0
fi

rows=0
if [ -f "runs/${EXP}/metrics.csv" ]; then
  rows=$(( $(wc -l < "runs/${EXP}/metrics.csv") - 1 ))
fi

ARGS=(--config "joint_training/config/${EXP}.yaml" --exp_name "$EXP" --out_dir runs
      --num_workers "$W" --metric_every "$METRIC_EVERY" --val_every "$VAL_EVERY"
      --epochs "$EPOCHS" --stop_epoch "$STOP")

if [ -f "runs/${EXP}/last.pth" ] && [ "$rows" -lt "$EPOCHS" ]; then
  echo "[run_one] ${EXP}: resuming after ${rows} epochs"
  ARGS+=(--resume "runs/${EXP}/last.pth")
else
  echo "[run_one] ${EXP}: fresh start (rows=${rows})"
fi

exec "$PY" -u joint_training/train.py "${ARGS[@]}"
