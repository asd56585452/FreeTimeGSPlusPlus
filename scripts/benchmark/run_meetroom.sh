#!/usr/bin/env bash
# FreeTimeGS++ Meet Room benchmark (undistorted shared data; CFG_SET env: ftgspp_noufm default, ftgspp_ufm). Safe to Ctrl-C / `docker stop $NAME` at any time and rerun:
# finished stages are skipped, an unfinished stage restarts from scratch (its partial output is removed).
#   bash scripts/benchmark/run_meetroom.sh [RUN_ROOT] [scene ...]
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="${1:?run root required}"; shift || true
SCENES="${*:-discussion trimming vrheadset}"
RAW=/media/tsaichenghan/2TBSSD/datasets/meetroom_undist
CFG_SET="${CFG_SET:-ftgspp_noufm}"          # configs/benchmark_n3dv/<CFG_SET>
IMAGE="${IMAGE:-asdggg/freetimegspp:latest}"
NAME="${NAME:-ftgspp-meetroom}"
case "$RUN" in /media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_*) ;; *) echo "use a benchmark_* dir" >&2; exit 1;; esac
mkdir -p "$RUN/work" "$RUN/output" "$RUN/cache/tcnn_rtc"
CODE="$RUN/code"
if [ ! -d "$CODE" ]; then   # freeze + hash the exact code used
  mkdir -p "$CODE"; rsync -a --exclude .git --exclude __pycache__ "$REPO"/{ftgspp,configs,scripts,pyproject.toml} "$CODE/"
  (cd "$CODE" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN/code_sha256.txt"
  git -C "$REPO" rev-parse HEAD > "$RUN/code_git_head.txt"; git -C "$REPO" diff > "$RUN/code_git_diff.patch"
else
  (cd "$CODE" && sha256sum -c --quiet "$RUN/code_sha256.txt") || { echo "frozen code modified" >&2; exit 1; }
fi
for S in $SCENES; do
  O="$RUN/output/$S"
  [ -f "$O/DONE.json" ] && { echo "SKIP $S"; continue; }
  AVAIL=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || { echo "less than 80G free" >&2; exit 1; }
  echo "=== $S $(date -Is)"
  docker run --rm --name "$NAME" --gpus all --shm-size 8g --memory 22g --memory-swap 22g --user "$(id -u):$(id -g)" \
    -e FTGS_NUM_WORKERS=4 -e FTGS_FRAMES_FROM_PNG=1 \
    -v "$RUN/cache/tcnn_rtc:/opt/venv/lib/python3.12/site-packages/tinycudann/rtc/cache" \
    -e HOME=/tmp -e XDG_CACHE_HOME="$RUN/cache" -e TORCH_HOME="$RUN/cache/torch" -e HF_HOME="$RUN/cache/hf" \
    -e PYTHONUNBUFFERED=1 -w "$RUN/work" \
    -v "$CODE:/opt/ftgspp:ro" -v "$RAW:$RAW:ro" -v "$RUN:$RUN" "$IMAGE" \
    bash -c "python /opt/ftgspp/scripts/benchmark/run_scene.py /opt/ftgspp/configs/benchmark_meetroom/$CFG_SET/$S.toml $O --gt-out $RUN/gt_check/$S \
" 2>&1 | tee -a "$O.log"
  # Unified eval in the same image as unified_eval_20261108 (has lpips v0.1 weights).
  docker run --rm --name ftgspp-eval --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch-cache \
    -v /home/tsaichenghan/.cache/torch:/torch-cache:ro -v "$CODE:/opt/ftgspp:ro" -v "$RAW:$RAW:ro" -v "$RUN:$RUN" -w /tmp \
    asdggg/3dgstream:latest python3 /opt/ftgspp/scripts/benchmark/eval_unified.py "$O" "$RAW/$S" native 2>&1 | grep -E "UNIFIED|Error|alignment" | tee -a "$O.log"
  [ -f "$O/unified_metrics.json" ] || { echo "scene $S failed" >&2; exit 1; }
  date -Is > "$O/DONE.json"
  rm -rf "$RUN/work/_extracted/$S" "$RUN/work/_memmap/$S" "$RUN/work/_points/$S" "$RUN/work/_flow/$S"   # only this run's intermediates
done
echo "ALL DONE $(date -Is)"
