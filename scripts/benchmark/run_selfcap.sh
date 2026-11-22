#!/usr/bin/env bash
# FreeTimeGS++ (paper final preset, UFM) on SelfCap, README FreeTimeGS protocol (configs/benchmark_selfcap/ftgspp).
# Safe to Ctrl-C / `docker stop ftgspp-selfcap` at any time and rerun: finished stages are skipped, an unfinished
# stage restarts from scratch (its partial output is removed).
#   bash scripts/benchmark/run_selfcap.sh [RUN_ROOT] [scene ...]
# Per scene: run_scene.py (extract..render, test renders + shared GT PNGs) -> eval_paper.py (upstream metric fns, paper
# comparison) -> eval_selfcap.py (unified definitions, asdggg/3dgstream image).
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="${1:-/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_selfcap_20261122}"; shift || true
SCENES="${*:-dance1 dance2 corgi1 corgi2 bike1 bike2}"
RAW=/media/tsaichenghan/2TBSSD/datasets/selfcap
IMAGE="${IMAGE:-asdggg/freetimegspp:ufm}"
NAME="${NAME:-ftgspp-selfcap}"
case "$RUN" in /media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_*) ;; *) echo "use a benchmark_* dir" >&2; exit 1;; esac
mkdir -p "$RUN/work" "$RUN/output" "$RUN/gt" "$RUN/cache/tcnn_rtc"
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
  case $S in dance*) SRC=hair;; corgi*) SRC=corgi;; bike*) SRC=bike;; esac
  [ -d "$RAW/$SRC/videos" ] && [ -d "$RAW/$SRC/optimized" ] || { echo "missing $RAW/$SRC (videos + optimized)" >&2; exit 1; }
  AVAIL=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 80 ] || { echo "less than 80G free" >&2; exit 1; }
  echo "=== $S $(date -Is)"
  DOCKER_COMMON=(--rm --gpus all --shm-size 8g --memory 22g --memory-swap 22g --user "$(id -u):$(id -g)"
    -e FTGS_NUM_WORKERS=4 -v "$RUN/cache/tcnn_rtc:/opt/venv/lib/python3.12/site-packages/tinycudann/rtc/cache"
    -e HOME=/tmp -e XDG_CACHE_HOME="$RUN/cache" -e TORCH_HOME="$RUN/cache/torch" -e HF_HOME="$RUN/cache/hf"
    -e PYTHONUNBUFFERED=1 -w "$RUN/work" -v "$CODE:/opt/ftgspp:ro" -v "$RAW:$RAW:ro" -v "$RUN:$RUN" "$IMAGE")
  docker run --name "$NAME" "${DOCKER_COMMON[@]}" \
    python /opt/ftgspp/scripts/benchmark/run_scene.py /opt/ftgspp/configs/benchmark_selfcap/ftgspp/$S.toml $O \
      --test-dir test --gt-out "$RUN/gt/$S" 2>&1 | tee -a "$O.log"
  [ -f "$O/paper_metrics.json" ] || docker run --name "$NAME-eval" "${DOCKER_COMMON[@]}" \
    python /opt/ftgspp/scripts/benchmark/eval_paper.py $O 2>&1 | grep -E "PAPER|Error" | tee -a "$O.log"
  docker run --rm --name ftgspp-eval --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch-cache \
    -v /home/tsaichenghan/.cache/torch:/torch-cache:ro -v "$CODE:/opt/ftgspp:ro" -v "$RUN:$RUN" -w /tmp \
    asdggg/3dgstream:latest python3 /opt/ftgspp/scripts/benchmark/eval_selfcap.py "$O" "$RUN/gt/$S" 2>&1 \
    | grep -E "UNIFIED|Error|alignment" | tee -a "$O.log"
  [ -f "$O/unified_metrics.json" ] && [ -f "$O/paper_metrics.json" ] || { echo "scene $S failed" >&2; exit 1; }
  date -Is > "$O/DONE.json"
  rm -rf "$RUN/work/_extracted/$S" "$RUN/work/_memmap/$S" "$RUN/work/_points/$S" "$RUN/work/_flow/$S"   # only this run's intermediates
done
echo "ALL DONE $(date -Is)"
