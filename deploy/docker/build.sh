#!/usr/bin/env bash
# Phase 4 — Build the Voxtral STT/TTS unified image and side-load into k3s
# containerd. The build context is the repo root because the Dockerfile copies
# scripts/, vendor/, and the prebuilt .venv from there.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

# Two tags: the canonical Phase 4 tag (voxtral-server:v0.1.0) and the
# legacy 'voxtral-voicestack:0.1.0' tag still referenced by the Phase 4
# K3s manifests committed earlier on phase-4-k3s. We retag rather than
# re-build to keep the build hermetic and idempotent.
PRIMARY_TAG="voxtral-server:v0.1.0"
LEGACY_TAG="voxtral-voicestack:0.1.0"

echo "[build] docker build → ${PRIMARY_TAG}"
docker build \
  -t "${PRIMARY_TAG}" \
  -t "${LEGACY_TAG}" \
  -f deploy/docker/Dockerfile \
  .

TAR=/tmp/voxtral-server-v0.1.0.tar
echo "[build] docker save → ${TAR}"
docker save "${PRIMARY_TAG}" "${LEGACY_TAG}" -o "${TAR}"

echo "[build] importing into k3s containerd"
if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
  sudo k3s ctr images import "${TAR}"
else
  echo "[build] sudo not available; trying direct k3s ctr (may fail)"
  k3s ctr images import "${TAR}"
fi

echo "[build] image listing in k3s containerd:"
sudo k3s ctr images ls | grep -E 'voxtral' || true
echo "[build] DONE"
