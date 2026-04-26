#!/usr/bin/env python3
"""Phase 1 GPU sanity check for AMD Strix Halo (gfx1151) via TheRock ROCm + PyTorch nightly.

Required env vars (set before running):
    HSA_OVERRIDE_GFX_VERSION=11.5.1
    PYTORCH_ROCM_ARCH=gfx1151
    MIOPEN_FIND_MODE=NORMAL
"""
from __future__ import annotations

import os
import sys
import time


def main() -> int:
    print("== Phase 1 GPU Sanity ==")
    for k in ("HSA_OVERRIDE_GFX_VERSION", "PYTORCH_ROCM_ARCH", "MIOPEN_FIND_MODE"):
        print(f"env {k}={os.environ.get(k, '<unset>')}")

    import torch

    print(f"torch version: {torch.__version__}")
    print(f"torch.version.hip: {getattr(torch.version, 'hip', None)}")
    print(f"torch.version.cuda: {getattr(torch.version, 'cuda', None)}")

    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        return 1

    n = torch.cuda.device_count()
    print(f"device_count: {n}")
    if n < 1:
        print("FAIL: no CUDA/ROCm devices visible")
        return 1

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_vram = props.total_memory / (1024 ** 3)
    print(f"device 0: {name}")
    print(f"total VRAM: {total_vram:.2f} GiB")

    if not any(tag in name for tag in ("AMD", "Radeon", "gfx")):
        print(f"FAIL: device name '{name}' lacks AMD/Radeon tag")
        return 1

    dev = torch.device("cuda:0")

    # Allocate ~1 GiB tensor on GPU (fp16 -> 2 bytes per elem)
    n_elem = (1 << 30) // 2  # 1 GiB / 2 bytes
    print(f"allocating ~1 GiB fp16 tensor ({n_elem} elements)...")
    big = torch.empty(n_elem, dtype=torch.float16, device=dev)
    big.fill_(1.0)
    torch.cuda.synchronize()
    print(f"  alloc OK; tensor bytes: {big.element_size() * big.numel() / (1024**3):.3f} GiB")

    # 1024x1024 fp16 matmul latency
    a = torch.randn(1024, 1024, dtype=torch.float16, device=dev)
    b = torch.randn(1024, 1024, dtype=torch.float16, device=dev)

    # warmup
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1000
    print(f"matmul 1024x1024 fp16 latency: {dt:.3f} ms/iter (avg of {iters})")

    free, total = torch.cuda.mem_get_info(dev)
    print(f"VRAM free: {free / (1024**3):.2f} GiB / total: {total / (1024**3):.2f} GiB")

    # cleanup
    del big, a, b, c
    torch.cuda.empty_cache()

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
