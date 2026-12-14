#!/usr/bin/env bash
# Keep both training streams alive overnight.
#
# Every 5 minutes it checks, for each stream, which experiment is currently due
# (first one without a .done flag) and whether its process is alive.  A dead
# process is restarted from runs/<exp>/last.pth, so a crash at 3 a.m. costs
# minutes instead of the rest of the night.  GPU idle time is logged as well.
#
#   setsid nohup bash scripts/watchdog.sh > logs/watchdog.log 2>&1 < /dev/null &
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY=${PYTHON:-/root/miniconda3/bin/python}
INTERVAL=${INTERVAL:-300}
STREAMS=${STREAMS:-"A:6:ablation_ours B:4:ablation_gan"}

log () { echo "[$(date '+%F %T')] $*"; }

while true; do
  # completion flag: a run that was resumed by this watchdog never goes through
  # queue.sh, so mark it done once the epoch budget is in the csv
  for e in rmof_ssim ablation_ours ablation_gan ablation_wgan; do
    [ -f "logs/${e}.done" ] && continue
    if [ -f "runs/${e}/metrics.csv" ]; then
      n=$(wc -l < "runs/${e}/metrics.csv")
      if [ "$n" -ge 2001 ]; then
        log "stream done: ${e} (${n} rows), flagging"
        touch "logs/${e}.done"
      fi
    fi
  done
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1)
  for stream in $STREAMS; do
    tag=${stream%%:*}
    rest=${stream#*:}
    workers=${rest%%:*}
    exps=${rest#*:}

    cur=""
    for e in ${exps//,/ }; do
      [ -f "logs/${e}.done" ] && continue
      cur=$e
      break
    done
    [ -z "$cur" ] && continue

    if pgrep -f "train.py --config config/${cur}.yaml" >/dev/null 2>&1; then
      prog=$(grep -a "Epoch\|epoch" "logs/${cur}.log" 2>/dev/null | tail -1 | grep -oE '^\[ep [0-9]+\]|[0-9]+/639' | tail -1)
      log "stream $tag | $cur running${prog:+ ($prog)} | gpu ${gpu}"
    else
      log "stream $tag | $cur DEAD, restarting via run_one.sh"
      setsid nohup bash joint_training/scripts/run_one.sh "$cur" "$workers" >> "logs/${cur}.log" 2>&1 < /dev/null &
      sleep 25
    fi
  done
  sleep "$INTERVAL"
done
