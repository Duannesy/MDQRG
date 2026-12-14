#!/usr/bin/env bash
# Run one or more experiments back to back, unattended.
#
#   bash scripts/queue.sh rmof_ssim ablation_ours        # instance 2 plan
#   bash scripts/queue.sh ablation_gan ablation_wgan     # instance 1 plan
#
# Each run writes logs/<exp>.log and continues from the previous one only if the
# previous run finished; a failed run is logged and the queue moves on so that a
# single crash does not idle the GPU for 30 hours.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY=${PYTHON:-/root/miniconda3/bin/python}
mkdir -p logs runs joint_training/logs
echo "[queue] start $(date -Is) : $*"
for exp in "$@"; do
  if [ -f "logs/${exp}.done" ]; then
    echo "[queue] skip $exp (already done)"
    continue
  fi
  echo "[queue] $(date -Is) -> $exp"
  "$PY" -u joint_training/train.py --config "joint_training/config/${exp}.yaml" --exp_name "$exp" --out_dir runs \
    --num_workers "${NUM_WORKERS:-0}" --metric_every "${METRIC_EVERY:-1}" \
    2>&1 | tee "logs/${exp}.log"
  status=${PIPESTATUS[0]}
  if [ "$status" -eq 0 ]; then
    touch "logs/${exp}.done"
    echo "[queue] $(date -Is) <- $exp finished"
  else
    echo "[queue] $(date -Is) <- $exp FAILED (exit $status), see logs/${exp}.log"
  fi
done
echo "[queue] all done $(date -Is)"
