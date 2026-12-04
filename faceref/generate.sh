#!/usr/bin/env bash
# Launch resident 8-GPU Sol-H3-FaceRef (or PNG-only ablation) workers across requested cases.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run.sh [--mode faceref|png-only] [--name NAME] [--transport rgb|mp4] CASE [CASE ...]

CASE is a 1-based index into inputs/cases.jsonl (1..4).

Modes:
  faceref   Full Sol-H3-FaceRef (fixed endpoints + 64 face ref tokens + 8-rank H3 VAE
            + YuNet/SFace tracking + LTX VideoConditionByMask). [default]
  png-only  Fixed-PNG ablation (fixed endpoints + 64 face ref tokens; skips H3 VAE,
            face tracking, and LTX video VAE encoding).

Environment overrides:
  SOL_ROOT             Root directory containing assets/, upstream/, inputs/ (default: repo root)
  H3_MODEL             Path to MiniMax-H3 checkpoint directory (default: $SOL_ROOT/assets/MiniMax-H3)
  LTX_TRANSFORMER      Path to LTX-2.5 22B transformer safetensors
  LTX_WORK             Node-local scratch/cache dir (default: /tmp/sol-h3-faceref-$USER)
  TRACKER_DIR          Path to tracker/ with models/{yunet,sface}.onnx (default: <repo>/tracker)
  CASES_FILE           JSONL prompt manifest (default: $SOL_ROOT/inputs/cases.jsonl)
  DEMO_IMAGE           Reference PNG path (default: $SOL_ROOT/inputs/demo-girl.png)
  E2E_RUN              Output directory for this run (default: <repo>/outputs/<timestamp>)
  H3_VAE_RANKS         8 (parallel, default), 1 (serial), or legacy (standalone decoder)
  FACE_RESIZE_WORKERS  CPU resize threads, 1..32 (default: 8)
  PYTHON_BIN           Python interpreter (default: $SOL_ROOT/venv/bin/python or python3)
EOF
}

name=""; arm=rgb; mode=faceref; cases=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --mode) mode="${2:?missing mode}"; shift 2 ;;
        --name) name="${2:?missing name}"; shift 2 ;;
        --transport) arm="${2:?missing transport}"; shift 2 ;;
        *[!0-9]*|'') echo "Unexpected argument: $1" >&2; exit 2 ;;
        *) ((10#$1 > 0)) || { echo "Cases are 1-based" >&2; exit 2; }
           cases+=("$((10#$1))"); shift ;;
    esac
done

[[ "$mode" == faceref || "$mode" == png-only ]] || { echo "Unknown mode: $mode" >&2; exit 2; }
[[ "$arm" == rgb || "$arm" == mp4 ]] || { echo "Unknown transport: $arm" >&2; exit 2; }
[[ -z "$name" || "$name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo "Invalid run name: $name" >&2; exit 2; }
((${#cases[@]})) || { usage; exit 2; }

jobs=()
for index in "${cases[@]}"; do jobs+=("$index-$arm"); done

code=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$code/.." && pwd)
vae_code="${SOL_VAE_CODE:-$repo_root/vae}"

export FACEREF_MODE="${mode//-/_}"
export SOL_ROOT="${SOL_ROOT:-$repo_root}"
export H3_MODEL="${H3_MODEL:-$SOL_ROOT/assets/MiniMax-H3}"
export TRACKER_DIR="${TRACKER_DIR:-$repo_root/tracker}"
export LTX_WORK="${LTX_WORK:-${TMPDIR:-/tmp}/sol-h3-faceref-${USER:-worker}}"
export LTX_TRANSFORMER="${LTX_TRANSFORMER:-$SOL_ROOT/assets/LTX-2.5/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors}"
raw_run="${E2E_RUN:-$repo_root/outputs/${name:-$(date -u +%Y%m%dT%H%M%SZ)-$$}}"
if [[ "$raw_run" != /* ]]; then
    raw_run="$PWD/$raw_run"
fi
export E2E_RUN="$raw_run"
if [[ -n "${SOL_SHM_DIR:-}" && "$SOL_SHM_DIR" != /* ]]; then
    export SOL_SHM_DIR="$PWD/$SOL_SHM_DIR"
fi
export E2E_N=${#jobs[@]}
export FACE_RESIZE_WORKERS="${FACE_RESIZE_WORKERS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a _gpus <<< "$CUDA_VISIBLE_DEVICES"
export SPARK_CP_WORLD="${SPARK_CP_WORLD:-${#_gpus[@]}}"
export H3_VAE_RANKS="${H3_VAE_RANKS:-$SPARK_CP_WORLD}"
export SOL_ATTN_BACKEND="${SOL_ATTN_BACKEND:-triton}"
export FASTVIDEO_FA4="${FASTVIDEO_FA4:-0}"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 FASTVIDEO_VSA_TRITON=1 SPARK_CP_H3_MERGE_UNTILE=0

if [[ "$FACEREF_MODE" != png_only && "$H3_VAE_RANKS" != legacy ]]; then
    [[ "$H3_VAE_RANKS" == 1 || "$H3_VAE_RANKS" == "$SPARK_CP_WORLD" ]] && [[ -f "$vae_code/vae_stage.py" ]] \
        || { echo "Missing/invalid H3 VAE rank binding: $vae_code (H3_VAE_RANKS=$H3_VAE_RANKS, SPARK_CP_WORLD=$SPARK_CP_WORLD)" >&2; exit 2; }
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "$SOL_ROOT/venv/bin/python" ]]; then
        PYTHON_BIN="$SOL_ROOT/venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 12), f"Python 3.12+ is required, got {sys.version.split()[0]}"'
export PYTHON_BIN

export PYTHONPATH="$code:$vae_code:$repo_root/runtime_base:$SOL_ROOT/upstream/fastvideo:$SOL_ROOT/upstream/fastvideo/fastvideo-kernel/python${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$LTX_WORK/tmp" SOL_STAGE2_CACHE="$LTX_WORK/cache" PYTHONDONTWRITEBYTECODE=1

mkdir -p "$TMPDIR" "$SOL_STAGE2_CACHE" "$(dirname "$E2E_RUN")"
mkdir "$E2E_RUN"

echo "Run directory (audio/video and timing receipts): $E2E_RUN"
exec "$PYTHON_BIN" "$code/entry.py" "${jobs[@]}"
