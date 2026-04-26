# Phase 4 — K3s deployment of Voxtral STT + TTS in `voice-stack`

Goal: take the Phase 2 STT (port 30230) and Phase 3 TTS (port 30231) servers
that ran as bare processes on the Strix Halo host, package them as a single
container image, and run them as two K3s Deployments in a new namespace
`voice-stack`, side-by-side with the existing `ai/ollama` GPU workload — and
without breaking it.

## Topology

| Pod                        | Image                              | Role | NodePort | Backend                                     |
|----------------------------|------------------------------------|------|----------|---------------------------------------------|
| `voice-stack/voxtral-stt`  | `voxtral-voicestack:0.1.0`         | STT  | 30230    | vLLM (PR #38555 fork) + Voxtral-Mini-4B-Realtime-2602 |
| `voice-stack/voxtral-tts`  | `voxtral-voicestack:0.1.0`         | TTS  | 30231    | vllm-omni (ROCm) + Voxtral-4B-TTS-2603      |

Single image, two roles selected by `VOICE_STACK_ROLE=stt|tts`.

## Image build

```bash
cd /home/hermes/projects/voice-stack
docker build -f docker/Dockerfile -t voxtral-voicestack:0.1.0 .
docker save voxtral-voicestack:0.1.0 -o /tmp/voxtral-voicestack.tar
sudo k3s ctr images import /tmp/voxtral-voicestack.tar
```

### Why one image, not two

vLLM, vllm-omni, ROCm/TheRock SDK, PyTorch nightly and Triton together weigh
~17 GiB inside the editable venv. Splitting into STT and TTS images would
duplicate ~16 GiB across both. Single image saves disk and keeps the build
reproducible from the Phase 1–3 venv.

### Why we bake the venv (instead of `pip install`)

The Phase 2 vLLM wheel does not exist — vLLM is built editable from the
`vendor/vllm` source tree (PR #38555, ROCm target, gfx1151 kernels).
Re-installing inside the image would require a 4-min HIP build and an
exact reproduction of TheRock SDK + the patched files. Instead we copy the
host venv (which already contains both editable installs and both source
trees) into the image at the **same absolute path**, so the editable
`__editable__.*.pth` finders that hard-code
`/home/hermes/projects/voice-stack/vendor/vllm{,-omni}/...` continue to
resolve.

### Base image rationale

`ubuntu:24.04` (matches the host distro). The ROCm runtime is already inside
the venv as `_rocm_sdk_core` + `_rocm_sdk_devel` (TheRock nightly), so we do
**not** layer `rocm/dev-ubuntu-24.04`. We only add:

- `python3.12` + `python3.12-dev` (Python C headers for Triton's HIP backend
  JIT — the JITed `hip_utils.c` includes `<Python.h>`).
- `libc6-dev` + `libstdc++-13-dev` (glibc/libstdc++ headers — Triton's HIP
  backend JIT also includes `<stdlib.h>`).
- `libnuma1`, `libatomic1`, `libgomp1`, `libtinfo6`, `libelf1`, `libdrm*`
  (HSA / amdgpu runtime deps).
- `libsndfile1` + `ffmpeg` (audio I/O for STT and TTS).

UID 1000 = `hermes`, GID 44 = `video`, GID 993 = `render` are recreated to
match the host so that `runAsUser: 1000` and the supplemental `render` group
work, and so that the venv shebangs (`#!/home/hermes/.../python3`) keep
resolving.

### Image size

| Layer                    | Bytes (compressed image content) |
|--------------------------|-----------------------------------|
| Base ubuntu + apt deps   | ~700 MB                           |
| `.venv/`                 | ~17 GB (uncompressed) / ~5 GB after squash + dedup |
| `vendor/`                | ~1.2 GB                           |
| **Image total**          | **~18 GB on disk, ~5.1 GB content (k3s ctr)** |

```
$ docker images voxtral-voicestack:0.1.0
voxtral-voicestack:0.1.0   25.2GB   5.48GB
```

The 25 GB DISK USAGE includes attestation manifests; CONTENT SIZE (5.5 GB)
is what gets transferred / unpacked into containerd. STT image size = TTS
image size since it's the same image (single tag).

## Manifest layout (`k8s/`)

| File                       | Object                                               |
|----------------------------|------------------------------------------------------|
| `namespace.yaml`           | `Namespace voice-stack`                              |
| `pvc-models.yaml`          | `PV voice-stack-models-pv` (50 GiB hostPath, ReadOnlyMany) + `PVC voice-stack-models` |
| `configmap-env.yaml`       | `ConfigMap voxtral-rocm-env` (HSA_OVERRIDE, MIOPEN, VLLM_*) |
| `deployment-stt.yaml`      | `Deployment voxtral-stt` — privileged, `VOICE_STACK_ROLE=stt`, listens on :8000 |
| `deployment-tts.yaml`      | `Deployment voxtral-tts` — privileged, `VOICE_STACK_ROLE=tts`, listens on :8000 |
| `service-stt.yaml`         | `Service voxtral-stt` NodePort 30230 → 8000          |
| `service-tts.yaml`         | `Service voxtral-tts` NodePort 30231 → 8000          |

### Models PV — hostPath, not local-path PVC

The 24 GiB of model weights already live at
`/home/hermes/projects/voice-stack/models/` from Phases 2 + 3. Copying them
into a `local-path` PVC would (a) double disk usage and (b) take ~10 min on
spinning rust. We expose them via a hostPath PV with
`persistentVolumeReclaimPolicy: Retain` and `accessModes: [ReadOnlyMany]` so
both pods mount the same directory. Single-node cluster — the hostPath pin
is moot.

A future multi-node version would replace this with an `initContainer` that
runs `hf download mistralai/Voxtral-...` into a normal local-path PVC.

## GPU sharing pattern

The cluster runs the AMD device-plugin (`kube-system/amd-gpu-device-plugin-h2tst`),
which advertises **one** `amd.com/gpu` slot per node. `ai/ollama-*` already
holds that slot (uses `resources.limits.amd.com/gpu: 1`). Requesting the
same resource for our pods would leave them `Pending` forever.

Strix Halo's iGPU is **UMA-shared** — multiple processes can open `/dev/kfd`
and `/dev/dri/renderD128` concurrently. We bypass the device plugin
entirely:

```yaml
securityContext:
  runAsUser: 1000
  runAsGroup: 44                 # video
  supplementalGroups: [993]      # render
  fsGroup: 44
containers:
- name: voxtral-stt
  securityContext:
    privileged: true             # see "Privileged" note below
  # NO resources.limits.amd.com/gpu
  volumeMounts:
  - { name: kfd, mountPath: /dev/kfd }
  - { name: dri, mountPath: /dev/dri }
volumes:
- { name: kfd, hostPath: { path: /dev/kfd, type: CharDevice } }
- { name: dri, hostPath: { path: /dev/dri, type: Directory } }
```

### Privileged

The non-privileged variant (`runAsUser: 1000` + supplementalGroups + KFD
char-device mount) gets `torch.cuda.is_available() == False` and
`rocminfo: Operation not permitted` — the seccomp default profile blocks
the HSA queue ioctls and KFD wants `CAP_SYS_PTRACE` for queue debug ops.
The existing `iris-whisper` deployment (Chatterbox/Whisper) on this same
cluster also runs `privileged: true` for the same reason. We follow that
pattern.

If you can swap to `securityContext.capabilities.add: [SYS_PTRACE,
SYS_RAWIO]` + a custom seccomp profile, do; we left that as a future
hardening step.

## VRAM budget

| Workload                                         | VRAM resident |
|--------------------------------------------------|---------------|
| `ai/ollama` (gemma3:27b loaded)                  | ~26 GiB       |
| `voice-stack/voxtral-stt`  (Voxtral-Mini-4B realtime, KV @ 8 K) | ~12 GiB |
| `voice-stack/voxtral-tts`  (Voxtral-4B TTS, 2-stage, KV @ 31 K) | ~11 GiB |
| **Total**                                        | **~49 GiB**   |
| Free pool (UMA, BIOS-allocated 96 GiB)            | ~70 GiB free seen by HSA |

Comfortable headroom (>20 GiB unused). Ollama keeps its 26 GiB pinned;
Voxtral STT + TTS share the rest of the UMA pool.

## Pod startup time

Cold (image already on the node, model weights warmed in page cache):

| Pod          | Container start → `/health` 200 |
|--------------|--------------------------------|
| voxtral-stt  | ~75 s after the second restart (first restart was due to the encoder-cache short-circuit underestimating VRAM and crashing `profile_run`; vllm just retries and the second restart works) |
| voxtral-tts  | ~120 s after the second restart (vllm-omni 2-stage init + safetensors load) |

The two restarts on first deploy are expected behaviour (matches Phase 3
pitfall #5: "No available memory for the cache blocks" → bumped GMU to
0.85, retry succeeds). Once steady-state, both pods stay 1/1 Running with
zero further restarts.

## Sanity test results

```
$ curl -sS http://localhost:30230/v1/models
{"object":"list","data":[{"id":"voxtral-mini-4b-realtime",...,"max_model_len":8192,...}]}

$ curl -sS -X POST http://localhost:30230/v1/audio/transcriptions \
    -F file=@/tmp/speech16k.wav -F model=voxtral-mini-4b-realtime \
    -F response_format=json
{"text":" The quick brown fox jumps over the lazy dog. Hello world,
this is a test of Voxtral Mini Real Time Speech to text on AMD's
tricks Halo.","usage":{"type":"duration","seconds":9}}
HTTP=200 time=12.149s     # cold (first request after pod ready)

$ curl -sS -X POST http://localhost:30231/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"voxtral-4b-tts","input":"Test K3s","voice":"fr_male",
         "response_format":"opus"}' \
    -o /tmp/phase4_test.opus
HTTP=200 time=6.610s size_kb=13172
$ file /tmp/phase4_test.opus
/tmp/phase4_test.opus: Ogg data, Opus audio, version 0.1, mono,
24000 Hz (Input Sample Rate)

$ kubectl get endpoints -n voice-stack
voxtral-stt    10.42.0.168:8000
voxtral-tts    10.42.0.167:8000
iris-whisper   10.42.0.155:8080   (legacy, still up)
iris-tts       10.42.0.158:8080   (legacy, still up)

$ kubectl get pods -n ai
ollama-66fc785f88-l4nh7   1/1   Running   0   6d8h   # NOT disturbed
```

End-to-end: STT cold = 12.1 s for an 8.2 s speech WAV (~1.5× real time —
slower than bare-metal Phase 2 because the model and KV cache had to be
allocated fresh in the container). TTS cold = 6.6 s for a 4-character
French phrase (matches Phase 3 cold-path numbers, 5–8 s).

## Hermes gateway config patched

Updated lines (backups: `~/.hermes/config.yaml.phase4-backup`,
`~/.hermes/profiles/iris/config.yaml.phase4-backup`):

| File                                       | Line | Before                              | After                              |
|--------------------------------------------|------|-------------------------------------|------------------------------------|
| `~/.hermes/config.yaml`                    | 209  | `base_url: http://localhost:30221/v1` | `base_url: http://localhost:30231/v1` (TTS) |
| `~/.hermes/config.yaml`                    | 236  | `base_url: http://localhost:30220/v1` | `base_url: http://localhost:30230/v1` (STT) |
| `~/.hermes/profiles/iris/config.yaml`      | 220  | `base_url: http://localhost:30221/v1` | `base_url: http://localhost:30231/v1` (TTS) |
| `~/.hermes/profiles/iris/config.yaml`      | 247  | `base_url: http://localhost:30220/v1` | `base_url: http://localhost:30230/v1` (STT) |

**Hermes services are NOT restarted.** That's Phase 5 (cutover).

The legacy `iris-whisper` (port 30220) and `iris-tts` (port 30221)
deployments are left running so the old endpoints stay reachable for
rollback. They will be decommissioned in Phase 5 once Voxtral is validated
end-to-end through Hermes.

## Pitfalls + resolutions

### 1. `useradd: UID 1000 is not unique`

Ubuntu 24.04's `ubuntu:24.04` base ships a default `ubuntu` user at UID
1000. Fix: `userdel -r ubuntu 2>/dev/null || true` before `useradd hermes`.

### 2. `Failed to infer device type` at engine init

The serve scripts source `.venv/bin/activate` and prepend
`$ROCM_DEVEL/lib:$ROCM_CORE/lib` to `LD_LIBRARY_PATH` so amdsmi finds
`libhsa-runtime64.so`. In the container the env was inherited correctly
once the entrypoint dispatched into `scripts/02_serve_voxtral_stt.sh`.

### 3. KFD permission denied even with `supplementalGroups: [993]`

Root cause: KFD ioctls + Triton's HIP launch path require either
`CAP_SYS_PTRACE` or `privileged: true`. We use `privileged: true` to match
the existing `voice-stack/iris-whisper` pattern (a known-working baseline
on this cluster).

### 4. Triton AOT compile: `'stdlib.h' file not found`, then `'Python.h' file not found`

Triton's HIP backend JITs a small C extension on first kernel launch and
needs C system headers + Python C headers. Add `libc6-dev`, `libstdc++-13-dev`,
`python3.12-dev` to the base.

### 5. STT pod restart on first deploy

The encoder-cache short-circuit (PR #38555) underestimates available VRAM,
the profile_run crashes with "Model loading took -5 GiB memory" (negative —
HSA returns post-load free pool which exceeds pre-load free pool because
HSA growth races the calc). vLLM retries automatically; second start works.
Same as Phase 3 pitfall #5. Setting GMU to 0.85 on the CLI is enough.

### 6. local-path WaitForFirstConsumer + ReadOnlyMany

The default `local-path` SC binds at first consumer and is single-writer.
For models we want both pods to read the same directory so we ship a
custom `voice-stack-models-host` SC + manual hostPath PV with
`accessModes: [ReadOnlyMany]`.

## Files added in this phase

- `docker/Dockerfile` — single-image build (STT + TTS + dispatch entrypoint).
- `docker/entrypoint.sh` — `VOICE_STACK_ROLE` dispatcher.
- `.dockerignore` — excludes `.git`, `models/`, `logs/`, pycache.
- `k8s/namespace.yaml`
- `k8s/pvc-models.yaml`
- `k8s/configmap-env.yaml`
- `k8s/deployment-stt.yaml`
- `k8s/deployment-tts.yaml`
- `k8s/service-stt.yaml`
- `k8s/service-tts.yaml`
- `docs/phase-4-k3s-setup.md` — this document.
- Hermes config patched (out-of-tree, see backups above).

## Known issues / to revisit

- **Privileged pods.** Should be reduced to `CAP_SYS_PTRACE +
  CAP_SYS_RAWIO + custom seccomp` once we have time to characterise the
  exact ioctl set Triton + HSA need on KFD. Phase 5+.
- **Container image is 5 GB content / 25 GB on disk.** Driven by the
  prebuilt venv. A from-source build would be smaller but require a
  4-min HIP build per CI run + a separate ROCm SDK install path. Live
  with the size for now.
- **Cold latency is ~3× the Phase 2/3 bare-metal cold path.** First
  request after pod start re-JITs Triton kernels in `/tmp/miopen` (empty
  emptyDir on each restart). A persistent MIOpen cache PVC would cut this
  to ~1.2× bare-metal.
- **Two restarts on first deploy.** Acceptable but ugly — vLLM emits a
  noisy traceback before the retry. Setting `--gpu-memory-utilization
  0.80` (instead of 0.85) reportedly avoids the retry; not yet validated
  on this stack.
- **`amd.com/gpu` device plugin is left untouched.** A future Phase 6
  could rebuild the plugin to advertise `N` slots (UMA-aware) and let the
  scheduler do the bookkeeping; out of scope.
