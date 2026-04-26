# Phase 3 — vLLM-Omni + Voxtral-4B-TTS-2603 (TTS)

Goal: serve Mistral's `Voxtral-4B-TTS-2603` text-to-speech model via the
official vLLM extension `vllm-omni`, on the same Strix Halo (`gfx1151`,
RDNA 3.5, ROCm 7.13.0a) stack we built in Phase 1 + Phase 2, side-by-side
with the Phase 2 STT server (port 30230).

## Stack chosen

**vllm-omni 0.18.0 (built from source, ROCm target)** — option (b) from the
task spec.

- vLLM main does **not** natively support Voxtral TTS. The TTS pipeline
  (text → audio tokens → audio tokenizer → 24 kHz waveform) is implemented
  in the `vllm-omni` extension repo (vllm-project/vllm-omni). Mistral's
  HF model card explicitly recommends it.
- The PyPI wheel (`uv pip install vllm-omni`) is CUDA-only. ROCm support
  exists in the source tree (`requirements/rocm.txt`,
  `vllm_omni/platforms/rocm/`, `docker/Dockerfile.rocm`) but no ROCm wheel
  is published, and the upstream guidance requires an editable install.
  We `git clone` and `VLLM_OMNI_TARGET_DEVICE=rocm uv pip install
  --no-build-isolation -e .` against the Phase 2 vLLM build.
- The transformers fallback was not needed — vllm-omni's pipeline (the
  AR generator stage + the audio tokenizer stage with a built-in
  `/v1/audio/speech` route) ran on Strix Halo with two small patches.

## Versions

| Component   | Version                                                                 |
|-------------|-------------------------------------------------------------------------|
| vllm-omni   | `0.1.dev1+g9da06690e.rocm` (editable install of upstream `main` HEAD)   |
| vLLM        | `0.18.1rc1.dev222+g999466092` (from Phase 2)                            |
| onnxruntime | `onnxruntime-rocm 1.22.2.post1` (replaces CUDA `onnxruntime`)           |
| Model       | `mistralai/Voxtral-4B-TTS-2603` (BF16, ~7.5 GiB safetensors + 20 voices)|

## Build / install

```bash
cd /home/hermes/projects/voice-stack
. .venv/bin/activate

# Replace any CUDA onnxruntime with the ROCm wheel (vllm-omni asks for either).
uv pip install onnxruntime-rocm

# Pull vllm-omni source tree.
git clone --depth 1 https://github.com/vllm-project/vllm-omni.git vendor/vllm-omni

# Editable install. VLLM_OMNI_TARGET_DEVICE=rocm forces requirements/rocm.txt
# (skips fa3-fwd which is CUDA-only) and stamps a ROCm version suffix.
cd vendor/vllm-omni
VLLM_OMNI_TARGET_DEVICE=rocm uv pip install --no-build-isolation -e .

# Pull the model (~8 GiB)
hf download mistralai/Voxtral-4B-TTS-2603 \
  --local-dir /home/hermes/projects/voice-stack/models/voxtral-4b-tts-2603
```

Run the server:

```bash
sg render -c "bash scripts/03_serve_voxtral_tts.sh"
# logs in logs/voxtral-tts-serve.log
```

`sg render -c …` is needed because `/dev/kfd` is `crw-rw---- root render`,
and the user's primary group must be `render` (or rebooted/relogged) for
torch to see the GPU. Hermes runs as a long-lived agent and didn't pick
up the `usermod -aG render` in its current session, so we wrap with `sg`.

## Memory footprint

Two pipeline stages share one GPU on Strix Halo:

| Stage              | Role                              | Model load | KV cache       |
|--------------------|-----------------------------------|------------|----------------|
| stage 0 (AR LM)    | Ministral-3-3B-Base text→audio-tok| 7.64 GiB   | 3.12 GiB / 31 440 tok |
| stage 1 (audio tok)| audio-tokens → 24 kHz waveform    | 0.63 GiB   | n/a (encoder-only)    |

Total resident on GPU at steady state: **~11.4 GiB** (model 8.27 + KV
3.12). Fits comfortably alongside the Phase 2 STT server (12.4 GiB) on
the 96 GiB UMA carveout.

`gpu-memory-utilization=0.85` is overridden on the CLI; the per-stage
defaults in `vllm_omni/deploy/voxtral_tts.yaml` (0.8 + 0.1) work too but
the encoder-cache short-circuit (PR #38555 path) under-reports available
VRAM, so KV cache size lands at ~0 GiB if you're too conservative.

## Latency

Cold (first request after server start), single GPU, eager mode, no
flash-attn:

| Phrase                                                                         | voice         | elapsed | audio | RTF   | TTFB ≈ elapsed (non-streaming) |
|--------------------------------------------------------------------------------|---------------|--------:|------:|------:|---:|
| "Bonjour Monsieur, voici votre rapport."                                       | `fr_male`     | 5546 ms | 2.49 s| 2.23  |    |
| "La météo aujourd'hui sera ensoleillée avec quelques nuages."                  | `fr_female`   | 4815 ms | 3.37 s| 1.43  |    |
| "Le serveur de synthèse vocale fonctionne correctement sur le GPU AMD."        | `casual_male` | 7664 ms | 8.41 s| 0.91  |    |

Throughput: 7–12 chars/s on the cold path. The published H200 RTF is
0.10 (concurrency 1), so we're ~9–22× slower wall-clock than an H200 at
single-stream. That's expected: enforce-eager + SDPA fallback (no
flash-attn on RDNA 3.5) + first-call MIOpen autotune.

We did not benchmark the streaming endpoint (`stream: true`,
`response_format: pcm`) in this phase — Phase 4 will exercise it under
load. For a 40-character utterance, end-to-end audio is ready in ~5 s
which is fine for a one-shot Telegram TTS reply.

Outputs (re-encoded to 24 kHz mono Opus 32 kbps for Telegram voice
bubbles via `ffmpeg`):

```
/tmp/phase3_v1.opus  9 952 B  fr_male
/tmp/phase3_v2.opus 13 364 B  fr_female
/tmp/phase3_v3.opus 30 814 B  casual_male
```

Audio quality: clean French prosody on `fr_male` and `fr_female`. The
`casual_male` voice (English-trained) on the technical FR phrase
produces an English-accented FR reading — expected; for FR content prefer
`fr_*`.

## Available voices

20 reference embeddings (see `docs/voxtral-tts-voices.md`):

```
ar_male, casual_female, casual_male, cheerful_female,
de_female, de_male, es_female, es_male,
fr_female, fr_male, hi_female, hi_male,
it_female, it_male, neutral_female, neutral_male,
nl_female, nl_male, pt_female, pt_male
```

The HF card promises "20 preset voices" with FR coverage — we have
exactly 2 FR-tagged reference voices (`fr_male`, `fr_female`); the
multilingual `neutral_*`, `casual_*`, and `cheerful_female` voices also
speak FR competently because the underlying model is multilingual. Tom
should A/B-test `fr_male` vs `casual_male` for telegram TTS.

## API

```
POST /v1/audio/speech         OpenAI-compatible non-streaming
POST /v1/audio/speech/stream  WebSocket-style chunked PCM
POST /v1/audio/speech/batch   Batch of items
GET  /v1/audio/voices         Lists preset + uploaded voices
POST /v1/audio/voices         Upload a custom reference voice
```

Request body example (matches the OpenAI spec):

```json
{
  "model": "voxtral-4b-tts",
  "input": "Bonjour Monsieur, voici votre rapport.",
  "voice": "fr_male",
  "response_format": "wav",
  "speed": 1.0
}
```

`response_format` accepts `wav | pcm | flac | mp3 | aac | opus`. Speeds
0.25–4.0 are post-processed via SoX inside vllm-omni; for our pipeline
we re-encode to Opus via `ffmpeg` post-hoc to keep the Telegram bot
single-format.

## Pitfalls + resolutions

### 1. `fa3-fwd` (NVIDIA-only) listed in `requirements/cuda.txt`

Avoided by setting `VLLM_OMNI_TARGET_DEVICE=rocm`, which makes
`setup.py` load `requirements/rocm.txt` instead. `fa3-fwd` is only
referenced from the diffusion ring-attention path (`vllm_omni/diffusion/
attention/backends/ring/`) — TTS doesn't need it.

### 2. `ImportError: cannot import name 'current_platform' from 'vllm.platforms'`

Triggered at `import vllm_omni`. Root cause: in `vllm/platforms/rocm.py`,
`_get_gcn_arch()` calls `logger.warning_once(...)` from inside the
amdsmi exception handler. `warning_once` imports
`vllm.distributed.parallel_state`, which imports `vllm.utils.system_utils`,
which does `from vllm.platforms import current_platform` — but we're
still mid-import of `vllm.platforms.rocm` so `current_platform` doesn't
exist yet. Cycle.

Fix (vendored patch on `vendor/vllm/vllm/platforms/rocm.py`): replace
`logger.warning_once` with plain `logger.warning` inside `_get_gcn_arch`.

`amdsmi.amdsmi_get_gpu_asic_info()` returns
`AMDSMI_STATUS_FILE_ERROR` on Strix Halo (target_graphics_version is
not exposed), so the fallback path is hit on every load. The fallback
then queries `torch.cuda.get_device_properties(...).gcnArchName` which
returns `"gfx1151"` correctly.

### 3. `RuntimeError: No HIP GPUs are available`

`torch.cuda.is_available()` returns `False` for the agent process
because Hermes' container/session has primary group `hermes` and didn't
pick up `render` even though the user is in the group. Workaround:
launch the server under `sg render -c '…'` so the child process gets
gid `render` and can open `/dev/kfd`. Long-term fix: relogin or run
under a systemd unit with `SupplementaryGroups=render video`.

### 4. `RuntimeError: view size is not compatible with input tensor's size and stride`

In `vllm_omni/model_executor/models/voxtral_tts/voxtral_tts_audio_tokenizer.py:602`,
the SDPA fallback returns a transposed (non-contiguous) tensor that
`.view()` refuses to flatten. The flash-attn path was contiguous so
this bug only surfaces on ROCm/non-flash builds.

Fix (vendored patch): change `.view(...)` to `.reshape(...)` on that
one line. Behaviour is identical on the flash-attn path
(reshape-is-view when contiguous) and works correctly on the SDPA path.

Will upstream this — it's a one-liner that helps every non-CUDA backend.

### 5. `ValueError: No available memory for the cache blocks`

Stage 0 with the deploy-yaml default (`gpu_memory_utilization: 0.8`) +
PR #38555's encoder-cache profiling skip caused vllm-omni to compute
"Available KV cache memory: 0.0 GiB (profiling fallback)" on the AR
stage. Bumping CLI `--gpu-memory-utilization 0.85` (which overrides
both stages) gave 3.12 GiB / 31 440 tokens, plenty for our use.

### 6. WARN `flash_attn is not installed`

Expected on ROCm — vllm-omni's audio tokenizer falls back to PyTorch
SDPA. Quality is identical; latency is higher than the H200 reference.
A future optimisation is to wire up `aiter` (ROCm flash-attn analog) in
the audio tokenizer; out of scope for Phase 3.

### 7. WARN `vLLM and vLLM-Omni appear to have mismatched major/minor versions`

vLLM-Omni stamps its pinned vLLM (0.18.0) at install time; we're on a
PR-#38555 fork at `0.18.1rc1.dev222+g999466092`. Patch-level mismatch,
no functional issue. Will re-pin when PR #38555 merges and we move to a
released vLLM.

## Files added in this phase

- `scripts/03_serve_voxtral_tts.sh` — serve script (port 30231).
- `vendor/vllm-omni/` — editable install (gitignored).
- `vendor/vllm/vllm/platforms/rocm.py` — patched (warning_once → warning,
  see pitfall 2). Local edit on the Phase 2 fork.
- `vendor/vllm-omni/vllm_omni/model_executor/models/voxtral_tts/`
  `voxtral_tts_audio_tokenizer.py` — patched (`.view → .reshape`, pitfall 4).
- `models/voxtral-4b-tts-2603/` — model weights (gitignored).
- `docs/phase-3-tts-setup.md` — this document.
- `docs/voxtral-tts-voices.md` — voice catalog.
- `logs/voxtral-tts-serve.log` — last server startup log.

## Known issues / to revisit

- **Cold latency 5–8 s wall-clock on short FR phrases.** SDPA fallback +
  enforce-eager. Streaming endpoint should drop TTFA dramatically; not
  benchmarked yet.
- **Side-by-side STT + TTS:** untested. Phase 4 (K3s) will explicitly
  isolate them with separate pods.
- **No flash-attn on ROCm** for the audio tokenizer. AITER integration
  is a Phase 5+ optimisation.
- **`onnxruntime-rocm 1.22.2.post1`** is the only published ROCm
  onnxruntime wheel; if vllm-omni bumps the requirement above 1.23 we'll
  need to build it ourselves.
