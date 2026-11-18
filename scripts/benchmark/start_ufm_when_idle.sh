#!/usr/bin/env bash
# Wait until START (default 01:00 next) and until nothing else uses Docker/GPU, then run the UFM benchmark.
#   nohup setsid bash scripts/benchmark/start_ufm_when_idle.sh [START] > LOG 2>&1 &
set -u
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
START="${1:-$(date -d 'tomorrow 01:00' '+%Y-%m-%d %H:%M')}"
[ "$(date +%H)" -lt 1 ] && [ -z "${1:-}" ] && START="$(date '+%Y-%m-%d') 01:00"
T=$(date -d "$START" +%s); echo "waiting for $START"
while [ "$(date +%s)" -lt "$T" ]; do sleep 60; done
while true; do
  C=$(docker ps -q | wc -l); G=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  [ "$C" -eq 0 ] && [ "$G" -eq 0 ] && break
  echo "$(date -Is) busy: containers=$C gpu_procs=$G; waiting"; sleep 60
done
echo "$(date -Is) idle -> starting UFM run"
exec bash "$HERE/run_n3dv_ufm.sh"
