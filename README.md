# voice-stack — Full Voxtral self-hosted on AMD Strix Halo

End-to-end voice assistant stack running 100% locally on AMD Ryzen AI MAX (Strix Halo, gfx1151) with **96 GB UMA**:

- **STT + LLM (fused)**: [Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (Apache-2.0)
- **TTS**: [Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) (CC-BY-NC-4.0, personal use)
- **Runtime**: vLLM ROCm + [PR #38555](https://github.com/vllm-project/vllm/pull/38555) (encoder cache hang fix for RDNA consumer GPUs)
- **Orchestration**: K3s, namespace `voice-stack`
- **Frontend**: Telegram bot via Hermes gateway

## Architecture

```
🎙 mic → Hermes Telegram bot
         ↓ WebSocket /v1/realtime
       Voxtral Realtime STT+LLM (vLLM ROCm, NodePort 30230)
         ↓ tools MCP (Letta, etc.)
       Voxtral TTS (vllm-omni ROCm, NodePort 30231)
         ↓ /v1/audio/speech
🎧 ogg → Hermes Telegram bot → user
```

## Hardware target

- **CPU**: AMD Ryzen AI MAX 395 (16C/32T Zen 5)
- **GPU**: AMD Radeon 8060S (gfx1151, RDNA 3.5)
- **Memory**: 128 GB unified (96 GB VRAM allocation, 32 GB RAM)
- **OS**: Linux (kernel ≥6.14 for ROCm 7 nightlies)

## Status

🚧 **Work in progress** — autonomous build in progress via Claude Code agent.

See [PHASES.md](./PHASES.md) for current build status.

## License

- Code: MIT
- Voxtral-4B-TTS-2603 weights: CC-BY-NC-4.0 (non-commercial only)
- Voxtral-Mini-4B-Realtime-2602 weights: Apache-2.0
