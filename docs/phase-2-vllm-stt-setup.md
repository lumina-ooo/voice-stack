# Phase 2 — vLLM (ROCm + PR #38555) + Voxtral-Mini-4B-Realtime-2602 STT

Goal: build vLLM from source against the Phase 1 ROCm/PyTorch stack on
Strix Halo (`gfx1151`, RDNA 3.5), then serve the fused
STT+LLM model `mistralai/Voxtral-Mini-4B-Realtime-2602` and verify a
real transcription end-to-end.

## TL;DR

```bash
cd /home/hermes/projects/voice-stack
. .venv/bin/activate

# vLLM source (PR #38555 fork branch — see below)
git clone --branch fix/encoder-cache-hang-rdna --single-branch \
  https://github.com/dondetir/vllm.git vendor/vllm

# ROCm "devel" overlay (cmake configs, headers, hipcc on PATH)
uv pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[devel]"
rocm-sdk init

# Make vLLM's runtime see the bundled `amdsmi` Python module
echo /home/hermes/projects/voice-stack/.venv/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi \
  > .venv/lib/python3.12/site-packages/amdsmi.pth

# Build (~4 min on this hardware — 39 HIP TUs)
bash vendor/build-vllm.sh

# Pull the model (~16 GiB, two safetensors copies for HF + Mistral formats)
hf download mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --local-dir models/voxtral-mini-4b-realtime-2602

# Serve on :30230 with the TRITON_ATTN backend (avoids the RDNA LDS overflow)
bash scripts/02_serve_voxtral_stt.sh
```

Sanity transcription of an espeak-ng generated 8.2 s WAV came back as:

> _"The quick brown fox jumps over the lazy dog. Hello world, this is a test
> of Voxtral Mini Real Time Speech to text on AMD's tricks Halo."_

(reference text was: _"…AMD Strix Halo."_ — only one substitution).

End-to-end latency: 5.6 s for the cold real-speech transcription, 3.3 s
warm for a 5 s synthetic WAV, on a single GPU worker.

## Versions

| Component | Version |
|-----------|---------|
| vLLM | `0.18.1rc1.dev222+g999466092.rocm713` (editable install from `vendor/vllm`) |
| vLLM commit | `999466092` (= PR #38555 head: `fix(rocm): skip encoder cache profiling on consumer RDNA GPUs`) |
| vLLM base commit | `43cc5138e` (just before PR #38555) |
| PR #38555 status | **OPEN** at the time of build → built from the fork branch `dondetir:fix/encoder-cache-hang-rdna` directly |
| PyTorch | `2.10.0+rocm7.13.0a20260417` (Phase 1) |
| Triton | `3.6.0+rocm7.13.0a20260417` (Phase 1) |
| ROCm SDK | `7.13.0a20260417` (TheRock nightly, Phase 1) |
| `rocm-sdk-devel` | `7.13.0a20260417` (added in Phase 2 — provides cmake configs + headers + `hipcc`) |

Build duration on Strix Halo (`MAX_JOBS=16`): **4 min 10 s** wall, 24 min CPU.
Only 39 HIP translation units are compiled when `PYTORCH_ROCM_ARCH=gfx1151`
(the kernels are compiled exactly once for that arch).

## Required env at build time

`vendor/build-vllm.sh` sets:

```bash
ROCM_DEVEL=$VENV/lib/python3.12/site-packages/_rocm_sdk_devel
ROCM_CORE=$VENV/lib/python3.12/site-packages/_rocm_sdk_core

VLLM_TARGET_DEVICE=rocm
PYTORCH_ROCM_ARCH=gfx1151
ROCM_PATH=$ROCM_DEVEL                  # cmake / FindHIP look here
HIP_PATH=$ROCM_DEVEL
HIP_ROOT_DIR=$ROCM_DEVEL
CMAKE_PREFIX_PATH=$ROCM_DEVEL/lib/cmake:$ROCM_DEVEL
PATH=$ROCM_DEVEL/bin:$ROCM_DEVEL/lib/llvm/bin:$ROCM_CORE/bin:$ROCM_CORE/lib/llvm/bin:$PATH
LD_LIBRARY_PATH=$ROCM_CORE/lib:$ROCM_DEVEL/lib:$LD_LIBRARY_PATH
HSA_OVERRIDE_GFX_VERSION=11.5.1
MAX_JOBS=16
NVCC_THREADS=1
CMAKE_BUILD_PARALLEL_LEVEL=16
VLLM_DISABLE_COMPILE_CACHE=1
```

Install command (no torch reinstall, we use the Phase 1 nightly):

```bash
python -m pip install --no-build-isolation -v -e .
```

We pre-install the build helpers via `uv pip install`:

```bash
uv pip install "cmake>=3.26.1,<4" "packaging>=24.2" \
  "setuptools>=77.0.3,<80.0.0" "setuptools-scm>=8" wheel \
  "jinja2>=3.1.6" "timm>=1.0.17" ninja pybind11
uv pip install -r vendor/vllm/requirements/common.txt
uv pip install numba==0.61.2 amd-quark conch-triton-kernels==1.2.1
uv pip install librosa soundfile mistral_common   # for /v1/audio/transcriptions
```

## Required env at serve time

`scripts/02_serve_voxtral_stt.sh`:

```bash
HSA_OVERRIDE_GFX_VERSION=11.5.1
PYTORCH_ROCM_ARCH=gfx1151
MIOPEN_FIND_MODE=NORMAL
ROCM_PATH=$VENV/.../_rocm_sdk_devel
HIP_PATH=$ROCM_PATH
PATH=$ROCM_DEVEL/bin:$ROCM_DEVEL/lib/llvm/bin:$ROCM_CORE/bin:$PATH
LD_LIBRARY_PATH=$ROCM_CORE/lib:$ROCM_DEVEL/lib:$LD_LIBRARY_PATH
VLLM_DISABLE_COMPILE_CACHE=1
VLLM_TARGET_DEVICE=rocm
VLLM_USE_V1=1
```

vLLM CLI:

```bash
vllm serve $MODEL_DIR \
  --host 0.0.0.0 --port 30230 \
  --served-model-name voxtral-mini-4b-realtime \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --attention-config '{"backend": "TRITON_ATTN"}'
```

The server exposes the OpenAI-compatible REST surface, plus the
`/v1/audio/transcriptions` STT endpoint **and** the WebSocket
`/v1/realtime` endpoint (auto-attached by the API server when the model
declares the `realtime` task — confirmed in the startup log:
`Supported tasks: ['generate', 'transcription', 'realtime']`).

## Memory footprint

```
Model loading took 8.48 GiB
Available KV cache memory: 3.88 GiB
GPU KV cache size: 1,984 tokens
Maximum concurrency for 8,192 tokens per request: 1.03x
```

Total resident on GPU at steady state: ~12.4 GiB
(model 8.48 + KV cache 3.88 + activations ε). Comfortable headroom on
the 96 GiB UMA carveout.

The encoder cache profile step is **skipped** by PR #38555:

```
Skipping encoder cache profiling on consumer RDNA GPU (Radeon 8060S Graphics):
MIOpen has no pre-compiled solver database for this architecture.
```

This is exactly the codepath the PR was added for; without it the engine
hangs on first multimodal request.

## Sanity test results

```
$ ffprobe /tmp/speech16k.wav
  Duration: 00:00:08.20, 16000 Hz, mono, pcm_s16le

$ curl -X POST http://127.0.0.1:30230/v1/audio/transcriptions \
    -F file=@/tmp/speech16k.wav \
    -F model=voxtral-mini-4b-realtime \
    -F response_format=json
{"text":" The quick brown fox jumps over the lazy dog. Hello world,
this is a test of Voxtral Mini Real Time Speech to text on AMD's
tricks Halo.","usage":{"type":"duration","seconds":9}}
elapsed_ms=5614
```

Synthetic 5 s tone WAV, warm runs (3 trials):

| run | end-to-end ms |
|-----|---------------|
| cold | 7660 |
|  1   | 3316 |
|  2   | 3343 |
|  3   | 3344 |

So cold ≈ 7.7 s (compile + decode warmup), warm ≈ 3.3 s wall-clock for
5 s of audio (~0.66 RTF). Real speech 8.2 s → 5.6 s wall-clock
(~0.68 RTF). For a streaming use case this should be well under
real-time once the WebSocket path is exercised; the REST path includes
re-encoding overhead per request.

## Pitfalls and resolutions

### 1. `python -m pip` doesn't exist in the venv

`uv venv` creates a venv without `pip` by default. `python -m pip ...`
is required by the vLLM build (`setup.py` calls it for the editable
install). Fix:

```bash
uv pip install pip
```

### 2. CMake can't find HIP — `Optional package HIP not found`

The Phase 1 install of `rocm` (`_rocm_sdk_core`) provides only runtime
libraries and `hipcc`. The cmake configs (`hip-config.cmake`,
`HIPConfig.cmake`, `FindHIP.cmake`, the rocm-* and hip-* package configs)
live in `_rocm_sdk_devel`, which is shipped as the `rocm[devel]`
extra. Install + initialise:

```bash
uv pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[devel]"
rocm-sdk init           # extracts ~1.6 GiB of headers/cmake/llvm into _rocm_sdk_devel
```

Then point cmake at it via `ROCM_PATH=$ROCM_DEVEL`,
`CMAKE_PREFIX_PATH=$ROCM_DEVEL/lib/cmake:$ROCM_DEVEL`, and put
`$ROCM_DEVEL/bin` ahead of `$ROCM_CORE/bin` on `PATH` so cmake finds
the devel `hipcc` first.

### 3. vLLM platform detection: `No module named 'amdsmi'`

`vllm.platforms.rocm.RocmPlatform` does
`import amdsmi`. TheRock SDK ships `amdsmi` as a regular Python package
under `_rocm_sdk_core/share/amd_smi/amdsmi/`, but doesn't put it on
`sys.path`. Fix with a `.pth` shim:

```bash
echo /home/hermes/projects/voice-stack/.venv/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi \
  > .venv/lib/python3.12/site-packages/amdsmi.pth
```

After this `current_platform.device_type == "cuda"` and
`type(current_platform).__name__ == "RocmPlatform"` (vLLM treats ROCm
as the CUDA-shaped device).

### 4. Triton `OutOfResources: shared memory, Required: 66048, Hardware limit: 65536`

The default ROCm attention backend (`ROCM_ATTN`) routes the decode path
through `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`'s
`kernel_paged_attention_2d`. With the Mistral text head shape
(num_query_heads=32, num_kv=8 → num_queries_per_kv=4, head_size=128)
and the default `block_size=16`, the Triton compiler allocates a
working set that overflows RDNA's 64 KiB LDS / CU limit (CDNA has
larger LDS, so this kernel is fine on MI-class cards).

Two paths fail:
- `--block-size 8` → "block_size not supported" by both ROCM_ATTN and
  TRITON_ATTN selectors.
- Default ROCM_ATTN backend → the LDS overflow above.

What works:

```bash
--attention-config '{"backend": "TRITON_ATTN"}'
```

`TRITON_ATTN` uses `vllm.v1.attention.backends.triton_attn`, which
emits a different kernel that fits inside RDNA's LDS budget. With this
flag the engine completes init, the realtime + transcription routers
attach, and end-to-end transcription succeeds.

### 5. `Multi-modal warmup failed`

Logged as a `WARNING` from `base.py:233` during startup. This is the
expected fallout of skipping encoder-cache profiling (PR #38555); the
warmup tries to call the encoder and is short-circuited. Server still
starts, multimodal requests still work — first one pays the JIT cost.

### 6. `Transformers does not recognize voxtral_realtime`

Logged as `WARNING ... config.py:1220` from `transformers`. This is
benign: vLLM has its **own** registration for `voxtral_realtime` in
`vllm/model_executor/models/voxtral_realtime.py` and falls back to it
when transformers can't load the config. The model still loads and
runs; this warning will go away once transformers ships native support
(merged but not yet in a release at the time of this build).

## Files added in this phase

- `vendor/build-vllm.sh` — reproducible build wrapper (gitignored along
  with the rest of `vendor/`).
- `scripts/02_serve_voxtral_stt.sh` — serve script with all required
  env + the TRITON_ATTN backend override.
- `docs/phase-2-vllm-stt-setup.md` — this document.
- `models/voxtral-mini-4b-realtime-2602/` — model weights (gitignored,
  ~16 GiB).
- `.venv/lib/python3.12/site-packages/amdsmi.pth` — `sys.path` shim for
  the bundled amdsmi (not in repo, but is recreated by anyone following
  the steps above).
- `.gitignore` — added `vendor/`.

## Known issues / to revisit

- **Cold latency**: ~7.7 s on first transcription. Most of that is JIT
  + kernel autotune. We're running with `--enforce-eager`. Once
  `torch.compile` is stable on gfx1151 we can flip eager off and benefit
  from CUDA graphs equivalents for an additional speedup.
- **KV cache budget is tight**: 3.88 GiB / 1984 tokens at
  `--max-model-len 8192` → concurrency 1.03×. For multi-stream serving
  we'll need to either lower `max_model_len`, raise GPU memory util, or
  accept fewer concurrent sessions. Tune in Phase 4 once we see real
  load.
- **Real-speech transcription has one substitution** ("Strix" →
  "tricks") on espeak-ng synthetic input. Likely an espeak diction
  artifact, not a model defect; revisit with a real microphone clip in
  Phase 5.
- **PR #38555 is still open upstream.** If/when it merges, we can drop
  the fork remote and pin to the merge commit + a short patch for the
  realtime task wiring.
