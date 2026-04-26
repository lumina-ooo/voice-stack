# syntax=docker/dockerfile:1.6
#
# Phase 4 — Voxtral STT/TTS unified image
#
# Strategy
# --------
# vLLM and vllm-omni are *editable* installs in the host venv at
# /home/hermes/projects/voice-stack/.venv with __editable__ .pth finders that
# reference vendor/vllm and vendor/vllm-omni *by absolute path*. To keep the
# install reproducible without re-running a 4-minute HIP build, we copy the
# whole repo (incl. .venv and vendor) into the image at the *same path* the
# host uses, so the editable .pth files keep resolving.
#
# Models are NOT baked in (they're 24 GiB). They are mounted at /models via
# hostPath PV in the K3s manifests.
#
# Base
# ----
# ubuntu:24.04 — matches the host distro (Strix Halo runs Ubuntu 24.04). The
# ROCm runtime is shipped *inside* the venv (TheRock _rocm_sdk_core +
# _rocm_sdk_devel under site-packages), so we don't need rocm/dev-ubuntu in
# the base. We only need glibc, libnuma, libatomic, and a couple of audio
# codecs for the sanity tools.
#
# Image size: ~18 GiB (driven by .venv = 17 GiB). Acceptable for local K3s
# since we side-load via `docker save | k3s ctr images import`.

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    libnuma1 libatomic1 libgomp1 libtinfo6 libelf1 \
    libdrm2 libdrm-amdgpu1 \
    libsndfile1 ffmpeg \
    libc6-dev libstdc++-13-dev \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Recreate the host UID layout so the venv's hard-coded shebangs and the
# editable .pth finder paths resolve identically to the host.
RUN userdel -r ubuntu 2>/dev/null || true \
 && (getent group render >/dev/null || groupadd -g 993 render) \
 && (getent group video  >/dev/null || groupadd -g 44 video) \
 && (getent passwd hermes >/dev/null || useradd -m -u 1000 -g users -G render,video hermes) \
 && mkdir -p /home/hermes/projects/voice-stack \
 && chown -R hermes:users /home/hermes

WORKDIR /home/hermes/projects/voice-stack

# Repository payload: scripts, vendor sources, and the prebuilt venv. The
# build context excludes models/, logs/, and __pycache__ via .dockerignore so
# we ship ~18 GiB instead of ~42 GiB.
COPY --chown=hermes:users scripts ./scripts
COPY --chown=hermes:users vendor ./vendor
COPY --chown=hermes:users .venv ./.venv
COPY --chown=hermes:users deploy/docker/entrypoint.sh /usr/local/bin/voice-stack-entrypoint
RUN chmod +x /usr/local/bin/voice-stack-entrypoint scripts/*.sh

# Ensure the venv's amdsmi shim is in place (Phase 2 pitfall #3). Idempotent.
RUN echo /home/hermes/projects/voice-stack/.venv/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi \
        > /home/hermes/projects/voice-stack/.venv/lib/python3.12/site-packages/amdsmi.pth

USER hermes
ENV PATH=/home/hermes/projects/voice-stack/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# Default to a no-op; entrypoint script picks STT or TTS via VOICE_STACK_ROLE
ENV VOICE_STACK_ROLE=stt
ENTRYPOINT ["/usr/local/bin/voice-stack-entrypoint"]
