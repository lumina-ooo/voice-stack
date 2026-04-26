#!/usr/bin/env bash
# Phase 2: serve Voxtral-Mini-4B-Realtime-2602 via vLLM ROCm on Strix Halo gfx1151
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Activate venv (Phase 1 baseline)
. .venv/bin/activate

ROCM_DEVEL="$REPO_ROOT/.venv/lib/python3.12/site-packages/_rocm_sdk_devel"
ROCM_CORE="$REPO_ROOT/.venv/lib/python3.12/site-packages/_rocm_sdk_core"

# ROCm runtime env (Strix Halo gfx1151 / RDNA 3.5)
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export PYTORCH_ROCM_ARCH=gfx1151
export MIOPEN_FIND_MODE=NORMAL
export ROCM_PATH="$ROCM_DEVEL"
export HIP_PATH="$ROCM_DEVEL"
export PATH="$ROCM_DEVEL/bin:$ROCM_DEVEL/lib/llvm/bin:$ROCM_CORE/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_CORE/lib:$ROCM_DEVEL/lib:${LD_LIBRARY_PATH:-}"

# vLLM runtime env (PR #38555 fix is in the build itself; these are the recommended
# safety toggles for RDNA consumer iGPUs to avoid encoder-cache hangs and compile cache
# corruption between runs).
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_TARGET_DEVICE=rocm
# vLLM v1 engine
export VLLM_USE_V1=1

MODEL_DIR="$REPO_ROOT/models/voxtral-mini-4b-realtime-2602"
PORT="${VOXTRAL_PORT:-30230}"
HOST="${VOXTRAL_HOST:-0.0.0.0}"
MAX_LEN="${VOXTRAL_MAX_LEN:-8192}"
GMU="${VOXTRAL_GPU_MEM_UTIL:-0.85}"

echo "=== Voxtral STT serve ==="
echo " model     : $MODEL_DIR"
echo " host:port : $HOST:$PORT"
echo " max len   : $MAX_LEN"
echo " gpu_mem_u : $GMU"
echo "==========================="

exec vllm serve "$MODEL_DIR" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name voxtral-mini-4b-realtime \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GMU" \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --attention-config '{"backend": "TRITON_ATTN"}' \
  "$@"
