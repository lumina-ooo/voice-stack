#!/usr/bin/env bash
# Phase 4 entrypoint: dispatch to STT or TTS serve script.
set -euo pipefail

REPO_ROOT="/home/hermes/projects/voice-stack"
cd "$REPO_ROOT"

# When running under K3s we get /models mounted from a hostPath PV. The
# Phase 2/3 scripts hard-code $REPO_ROOT/models/<name>, so symlink.
if [[ -d /models && ! -e "$REPO_ROOT/models" ]]; then
  ln -sfn /models "$REPO_ROOT/models"
fi

# MIOpen scratch dirs (configmap points env at /tmp/miopen)
mkdir -p /tmp/miopen "$HOME/.cache" || true

ROLE="${VOICE_STACK_ROLE:-stt}"
case "$ROLE" in
  stt)
    echo "[entrypoint] role=STT  port=${VOXTRAL_PORT:-30230}"
    exec bash scripts/02_serve_voxtral_stt.sh "$@"
    ;;
  tts)
    echo "[entrypoint] role=TTS  port=${VOXTRAL_TTS_PORT:-30231}"
    exec bash scripts/03_serve_voxtral_tts.sh "$@"
    ;;
  shell)
    exec bash "$@"
    ;;
  *)
    echo "[entrypoint] unknown VOICE_STACK_ROLE=$ROLE (want stt|tts|shell)" >&2
    exit 2
    ;;
esac
