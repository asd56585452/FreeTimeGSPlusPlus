#!/usr/bin/env bash
# FreeTimeGS++ WITH UFM init (paper final preset) - separate run dir, image and container; never touches the no-UFM run.
#   bash scripts/benchmark/run_n3dv_ufm.sh [RUN_ROOT] [scene ...]
# Pause: pkill -f run_n3dv.sh; docker stop ftgspp-n3dv-ufm   Resume: rerun this script.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="${1:-/media/tsaichenghan/2TBSSD/FreeTimeGSPlusPlus/benchmark_ufm_20261119}"; shift || true
CFG_SET=ftgspp_ufm IMAGE=asdggg/freetimegspp:ufm NAME=ftgspp-n3dv-ufm exec bash "$HERE/run_n3dv.sh" "$RUN" "$@"
