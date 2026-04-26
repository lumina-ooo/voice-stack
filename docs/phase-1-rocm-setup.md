# Phase 1 — ROCm (TheRock nightly) + PyTorch nightly + GPU sanity

Hardware: AMD Ryzen AI MAX+ 395 "Strix Halo" with Radeon 8060S iGPU
(`gfx1151`, RDNA 3.5, 96 GB VRAM allocated via UMA, 32 GB system RAM).

OS: Ubuntu 24.04 (`6.17.0-1017-oem`).

## TL;DR

```bash
cd /home/hermes/projects/voice-stack
uv venv --python 3.12 .venv
. .venv/bin/activate

export HSA_OVERRIDE_GFX_VERSION=11.5.1
export PYTORCH_ROCM_ARCH=gfx1151
export MIOPEN_FIND_MODE=NORMAL

uv pip install \
  --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ \
  torch torchaudio torchvision rocm

# Run with render+video group access (current shell may not yet have them):
sg render -c "sg video -c '. .venv/bin/activate && \
  HSA_OVERRIDE_GFX_VERSION=11.5.1 PYTORCH_ROCM_ARCH=gfx1151 MIOPEN_FIND_MODE=NORMAL \
  python scripts/01_gpu_sanity.py'"
```

## Versions installed

From `https://rocm.nightlies.amd.com/v2/gfx1151/` on 2026-04-26:

| Package                       | Version                          |
|-------------------------------|----------------------------------|
| `rocm` (TheRock meta)         | `7.13.0a20260417`                |
| `rocm-sdk-core`               | `7.13.0a20260417`                |
| `rocm-sdk-libraries-gfx1151`  | `7.13.0a20260417`                |
| `torch`                       | `2.10.0+rocm7.13.0a20260417`     |
| `torchaudio`                  | `2.10.0+rocm7.13.0a20260417`     |
| `torchvision`                 | `0.25.0+rocm7.13.0a20260417`     |
| `triton`                      | `3.6.0+rocm7.13.0a20260417`      |
| `numpy`                       | `2.4.3`                          |
| Python                        | `3.12.3` (system, used by `uv`)  |

`torch.version.hip` reports `7.13.26154`. `torch.version.cuda` is `None`
(this is a HIP/ROCm build that exposes the CUDA-shaped API).

## Required runtime env vars

Set these in any shell that runs ROCm workloads on `gfx1151`:

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1   # gfx1151 not in the support matrix; force it
export PYTORCH_ROCM_ARCH=gfx1151         # tells torch/triton to JIT for this arch
export MIOPEN_FIND_MODE=NORMAL           # avoid MIOpen solver-DB / find-DB hiccups
```

The user must also be in the `render` and `video` groups (see "Pitfalls" below).

## Sanity check output

`scripts/01_gpu_sanity.py` (full log):

```
== Phase 1 GPU Sanity ==
env HSA_OVERRIDE_GFX_VERSION=11.5.1
env PYTORCH_ROCM_ARCH=gfx1151
env MIOPEN_FIND_MODE=NORMAL
torch version: 2.10.0+rocm7.13.0a20260417
torch.version.hip: 7.13.26154
torch.version.cuda: None
device_count: 1
device 0: Radeon 8060S Graphics
total VRAM: 15.49 GiB
allocating ~1 GiB fp16 tensor (536870912 elements)...
  alloc OK; tensor bytes: 1.000 GiB
matmul 1024x1024 fp16 latency: 0.068 ms/iter (avg of 50)
VRAM free: 70.15 GiB / total: 15.49 GiB
PASS
```

Note the curious VRAM numbers: `torch.cuda.get_device_properties(0).total_memory`
returns the dedicated GTT/VRAM carveout reported by the kernel (~15.5 GiB),
while `torch.cuda.mem_get_info` returns the *full* HSA-visible UMA pool
(~70 GiB free). On Strix Halo with UMA this is expected — actual usable VRAM
is governed by the BIOS UMA split (configured to ~96 GiB) and dynamic GTT
growth, not the `total_memory` field. Treat `mem_get_info` as the source of
truth for capacity planning, and budget conservatively.

## Pitfalls and resolutions

### 1. `/dev/kfd` permission denied — render/video group missing

Initial run: `torch.cuda.is_available()` returned `False` and `rocminfo`
printed `Unable to open /dev/kfd read-write: Permission denied`. `hermes`
was in `sudo,users,docker,tse` but not in `render` or `video`.

Fix:

```bash
sudo usermod -aG render,video hermes
# New logins inherit the groups; for the current shell use sg(1):
sg render -c "sg video -c '<cmd>'"
```

After that, `rocminfo` enumerated Agent 2 = `gfx1151` and PyTorch sees the
GPU. For all subsequent phases the user should re-login or run inside a
shell launched via `sg render -c …` until the next session.

### 2. Wheel index discovery

There is no single "stable" tag in `https://rocm.nightlies.amd.com/v2/gfx1151/`.
Just point pip/uv at that index and let it resolve the latest matching wheel
for the current Python (we got `cp312-linux_x86_64`). The `rocm` package
itself is the TheRock SDK runtime and pulls in `rocm-sdk-core` and
`rocm-sdk-libraries-gfx1151`.

### 3. lemonade-sdk

`https://github.com/lemonade-sdk/lemonade` is still AMD's official
Strix-Halo umbrella (LLM serving + Ryzen AI APIs), but for raw PyTorch /
vLLM workloads it is *not* required — TheRock + the official PyTorch ROCm
nightly is the canonical lower-level stack and is what we install here.
We may revisit lemonade in later phases for NPU offload, but Phase 1 does
not need it.

### 4. `torch.version.cuda is None`

Expected: this is a HIP build. `torch.cuda.*` is the public API surface and
works as on NVIDIA. Anything that branches on `torch.version.cuda` needs to
also accept `torch.version.hip`.

## Files added in this phase

- `scripts/01_gpu_sanity.py` — the sanity check
- `docs/phase-1-rocm-setup.md` — this document
- `.venv/` — local Python 3.12 venv with ROCm + PyTorch nightly
  (gitignored)

## Known issues / to revisit

- `torch.cuda.get_device_properties(0).total_memory` under-reports VRAM on
  UMA. Need to use `torch.cuda.mem_get_info` (or `rocm-smi`) for capacity
  decisions in Phase 2 (vLLM `--gpu-memory-utilization` will need tuning).
- Nightly date `20260417` was the latest `cp312` Linux wheel at install
  time. Pin/lock once Phase 2 vLLM build succeeds against it.
