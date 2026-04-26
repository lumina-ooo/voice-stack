#!/usr/bin/env bash
# Phase 3: serve Voxtral-4B-TTS-2603 via vLLM-Omni on Strix Halo gfx1151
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

# vLLM runtime env (PR #38555 fork; consumer RDNA safety toggles)
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_TARGET_DEVICE=rocm
export VLLM_USE_V1=1

MODEL_DIR="$REPO_ROOT/models/voxtral-4b-tts-2603"
PORT="${VOXTRAL_TTS_PORT:-30231}"
HOST="${VOXTRAL_TTS_HOST:-0.0.0.0}"
GMU="${VOXTRAL_TTS_GPU_MEM_UTIL:-0.85}"

echo "=== Voxtral TTS serve (vLLM-Omni) ==="
echo " model     : $MODEL_DIR"
echo " host:port : $HOST:$PORT"
echo " gpu_mem_u : $GMU (override, applied to both pipeline stages)"
echo "===================================="

# vllm-omni's `vllm serve --omni` wraps vllm CLI. We override the deploy
# YAML's per-stage gpu_memory_utilization with a single CLI value because
# Strix Halo's UMA profiling underestimates available VRAM during the
# encoder-cache short-circuit on consumer RDNA (PR #38555 path).
#
# --attention-backend TRITON_ATTN avoids the RDNA LDS overflow we hit in
# Phase 2; the omni rocm platform also defaults to TRITON_ATTN, but we set
# it explicitly so behaviour is reproducible.
exec vllm serve "$MODEL_DIR" \
  --omni \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name voxtral-4b-tts \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --gpu-memory-utilization "$GMU" \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --attention-backend TRITON_ATTN \
  "$@"
