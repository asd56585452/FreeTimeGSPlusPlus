#!/usr/bin/env bash
# FreeTimeGS++ (paper final preset, UFM) on Panoptic Sports (640x360, 150 frames, 27 train / 4 test cameras). Resumable like run_meetroom.sh.
#   [CFG_SET=ftgspp_ufm|ftgspp_ufm_ks5] [FIX_CHEIRAL=0|1] [NEAR=0.2] bash scripts/benchmark/run_panoptic.sh RUN_ROOT [scene ...]
# Near plane 0.2 for training and rendering (original 3DGS / D3DGS rasterizer value). FIX_CHEIRAL=1 corrects the in-front-of-camera test
# of ftgspp/init/points.py (default 0 = upstream).
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="${1:?run root required}"; shift || true
SCENES="${*:-basketball boxes football juggle softball tennis}"
D=/media/tsaichenghan/2TBSSD; RAW=$D/Prior4DGS/panoptic; GT=$D/datasets/panoptic_sports
CFG_SET="${CFG_SET:-ftgspp_ufm}"; FIX_CHEIRAL="${FIX_CHEIRAL:-0}"; NEAR="${NEAR:-0.2}"
IMAGE="${IMAGE:-asdggg/freetimegspp:ufm}"; NAME="${NAME:-ftgspp-panoptic}"
SEED_CACHE="${SEED_CACHE:-$D/FreeTimeGSPlusPlus/benchmark_meetroom_ufm_20261127_r3/cache}"   # model weights, so no download is timed
case "$RUN" in $D/FreeTimeGSPlusPlus/benchmark_panoptic_*) ;; *) echo "use a benchmark_panoptic_* dir" >&2; exit 1;; esac
mkdir -p "$RUN/work" "$RUN/output" "$RUN/cache/tcnn_rtc"
for c in hf torch; do [ -d "$RUN/cache/$c" ] || cp -al "$SEED_CACHE/$c" "$RUN/cache/$c"; done   # hard links, no extra space
CODE="$RUN/code"; SET="CFG_SET=$CFG_SET FIX_CHEIRAL=$FIX_CHEIRAL NEAR=$NEAR"
if [ ! -d "$CODE" ]; then   # freeze + hash the exact code and settings used
  mkdir -p "$CODE"; rsync -a --exclude .git --exclude __pycache__ "$REPO"/{ftgspp,configs,scripts,pyproject.toml} "$CODE/"
  (cd "$CODE" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN/code_sha256.txt"
  git -C "$REPO" rev-parse HEAD > "$RUN/code_git_head.txt"; git -C "$REPO" diff > "$RUN/code_git_diff.patch"; echo "$SET" > "$RUN/settings.txt"
else
  (cd "$CODE" && sha256sum -c --quiet "$RUN/code_sha256.txt") || { echo "frozen code modified" >&2; exit 1; }
  [ "$(cat "$RUN/settings.txt")" = "$SET" ] || { echo "settings differ from $RUN/settings.txt" >&2; exit 1; }
fi
for S in $SCENES; do
  O="$RUN/output/$S"
  [ -f "$O/DONE.json" ] && { echo "SKIP $S"; continue; }
  AVAIL=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 20 ] || { echo "less than 20G free" >&2; exit 1; }
  echo "=== $S $SET $(date -Is)"
  docker run --rm --name "$NAME" --gpus all --ipc=host --shm-size=8g --memory=26g --user "$(id -u):$(id -g)" \
    -e FTGS_NUM_WORKERS=4 -e OMP_NUM_THREADS=4 -e FTGS_FRAMES_FROM_PNG=1 -e FTGS_NEAR_PLANE="$NEAR" -e FTGS_FIX_CHEIRAL="$FIX_CHEIRAL" \
    -v "$RUN/cache/tcnn_rtc:/opt/venv/lib/python3.12/site-packages/tinycudann/rtc/cache" \
    -e HOME=/tmp -e XDG_CACHE_HOME="$RUN/cache" -e TORCH_HOME="$RUN/cache/torch" -e HF_HOME="$RUN/cache/hf" \
    -e PYTHONUNBUFFERED=1 -w "$RUN/work" \
    -v "$CODE:/opt/ftgspp:ro" -v "$RAW:$RAW:ro" -v "$RUN:$RUN" "$IMAGE" \
    python /opt/ftgspp/scripts/benchmark/run_scene.py /opt/ftgspp/configs/benchmark_panoptic/$CFG_SET/$S.toml "$O" --test-dir renders \
    2>&1 | tee -a "$O.log"
  docker run --rm --name ftgspp-eval --gpus all --ipc=host --shm-size=8g --memory=26g --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e TORCH_HOME=/torch-cache -v /home/tsaichenghan/.cache/torch:/torch-cache:ro -v "$CODE:/opt/ftgspp:ro" -v "$GT:$GT:ro" -v "$RUN:$RUN" -w /tmp \
    asdggg/3dgstream:latest python3 /opt/ftgspp/scripts/benchmark/eval_unified_panoptic.py "$O/renders" "$GT/$S" 2>&1 \
    | grep -E "UNIFIED|Error|alignment|vs GT" | tee -a "$O.log"
  [ -f "$O/renders/unified_metrics.json" ] || { echo "scene $S failed" >&2; exit 1; }
  cp "$O/renders/unified_metrics.json" "$O/unified_metrics.json"; date -Is > "$O/DONE.json"
  rm -rf "$RUN/work/_extracted/$S" "$RUN/work/_memmap/$S" "$RUN/work/_points/$S" "$RUN/work/_flow/$S"   # only this run's intermediates
done
echo "ALL DONE $(date -Is)"
