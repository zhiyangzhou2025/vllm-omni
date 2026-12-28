# Sophon-Realtime v2 full-duplex voice assistant — NVIDIA GPUs

Serve Sophon-Realtime v2 as a live full-duplex spoken dialogue assistant over
`/v1/realtime?duplex=1`. The DuplexJev thinker reasons, then synthesizes speech
through the Sophon-TTS-Flash Talker and a Qwen3-TTS Code2Wav stage. The model
takes 16 kHz mono PCM audio and returns 24 kHz PCM speech with an optional
transcript.

## Supported model contract

| Task | Input | Output |
| ---- | ----- | ------ |
| Full-duplex spoken dialogue | 16 kHz mono PCM over WebSocket, 20 ms frames | 24 kHz mono PCM audio + transcript text |
| Multi-session | Up to 2 concurrent sessions on one two-GPU deployment | — |

**Checkpoint:** [`adventists-ai/Sophon-Realtime-v2-29B`](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B)
at revision `15ec51a36e4dc9292c9c81df40198e2ed92f8e7c`.

The package contains a `thinker/` directory (DuplexJev 27B, same architecture as
the standalone DuplexJev recipe), a `talker/` directory (Sophon-TTS-Flash 3B
CustomVoice Talker), `talker/speech_tokenizer/` (Code2Wav), and a `prompts/`
directory with the session persona (`about.txt`, `system_en.txt`). The plugin
reads all three directories at first connection; the deployment fails at session
init if `prompts/` is missing.

## References

- Upstream: [adventists-ai/duplexjev](https://github.com/adventists-ai/duplexjev),
  [adventists-ai/sophon-realtime](https://github.com/adventists-ai/sophon-realtime)
- Standalone DuplexJev recipe: [`recipes/adventists-ai/DuplexJev.md`](./DuplexJev.md)
- Full-duplex serving API: [`docs/serving/realtime_duplex_api.md`](../../docs/serving/realtime_duplex_api.md)

## Hardware

The pipeline needs two CUDA GPUs in one node, one per stage group:

- **Stage 0 — DuplexJev thinker:** one GPU with ~55 GiB free HBM (bf16 weights
  ~51 GiB plus KV at `gpu_memory_utilization: 0.85`).
- **Stage 1 — Sophon-TTS-Flash Talker and Stage 2 — Qwen3-TTS Code2Wav:**
  co-located on a second GPU via split `gpu_memory_utilization` (0.18 and 0.30).

Any NVIDIA GPU pair meeting these budgets works with the deploy config below;
inter-GPU bandwidth only affects the Stage 1→2 connector, which also runs over
NVLink in the qualified node. Qualification was performed on 2× H100 80 GB
HBM3 (see the evidence section); other NVIDIA GPUs were not re-measured.

## Software environment

| Item | Value |
| ---- | ----- |
| OS | Ubuntu 24.04 (inside container) |
| Python | 3.12.3 |
| NVIDIA driver | 580.105.08 |
| CUDA | 13.0 |
| vLLM | 0.35.0 |
| Transformers | 5.22.0 |
| PyTorch | 2.14.0+cu132 |
| Container | `docker.xuanyuan.run/vllm/vllm-omni:v0.35.0rc1` |
| vLLM-Omni commit | `b98ab29578b56a2e07850cd08d31b94445350e30` |

Use the RC1 container or a matching source checkout. An Omni checkout is
required for the native DuplexJev registration, Sophon-TTS-Flash Talker, and
the duplex pipeline; the upstream vLLM wheel alone is insufficient.

## Command

Set `CHECKPOINTS` to the directory containing the downloaded
`Sophon-Realtime-v2-29B/` package.

```bash
export CHECKPOINTS=/path/to/checkpoints

CUDA_VISIBLE_DEVICES=0,1 vllm serve "$CHECKPOINTS/Sophon-Realtime-v2-29B" \
  --omni --host 127.0.0.1 --port 8890 --served-model-name sophon-realtime \
  --deploy-config vllm_omni/deploy/sophon_realtime_v2.yaml \
  --stage-init-timeout 720 --init-timeout 900
```

The deploy config places Stage 0 on logical device `0` (GPU 0) and Stages 1–2
on logical device `1` (GPU 1). Stages 1 and 2 co-locate on a single physical
device via split `gpu_memory_utilization` (0.18 and 0.30 respectively). Do not
set `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless you have verified physical slot order.

Stage 0 weights are ~51 GiB (14 shards) and Stage 1 weights are ~3.6 GiB.
Loading from a slow network filesystem can exceed the stage init timeout. If
the service times out during init, copy the checkpoint package — including
`thinker/`, `talker/`, `talker/speech_tokenizer/` and `prompts/` — to a local
NVMe path with `cp -a` and pass that path to `vllm serve` instead.

## Verification

Connect a WebSocket client to `ws://127.0.0.1:8890/v1/realtime?duplex=1`:

```python
import asyncio, base64, json, wave
import websockets

async def verify():
    async with websockets.connect(
        "ws://127.0.0.1:8890/v1/realtime?duplex=1&autostart=0&model=sophon-realtime"
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "model": "sophon-realtime",
                "modalities": ["text", "audio"],
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": None,
            },
        }))
        # read session.created / session.updated
        for _ in range(2):
            print(json.loads(await ws.recv())["type"])

        # send 2 s of silence to trigger a commit
        frame = bytes(640)  # 20 ms at 16 kHz
        for _ in range(100):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "format": "pcm16",
                "sample_rate_hz": 16000,
                "audio": base64.b64encode(frame).decode(),
            }))
        # wait for the first audio delta (allow up to 60 s cold-start)
        event = {}
        while event.get("type") != "response.output_audio.delta":
            event = json.loads(await ws.recv())
        print("first audio delta received:", len(base64.b64decode(event["delta"])), "bytes")

asyncio.run(verify())
```

A warm run produces the first audio packet within ~0.13 s of the commit
timestamp (see evidence). Cold-start first audio takes ~15 s: the code-predictor
frame graphs are compiled once at stage startup (before the service reports
healthy), and the remaining cold cost is Stage 0 thinker prefill on the first
request.

## Supported features

| Feature | Status |
| ------- | ------ |
| Full-duplex speech input/output over `/v1/realtime?duplex=1` | ✅ Qualified (see evidence) |
| Concurrent sessions | ✅ 2 sessions qualified; `max_sessions: 2` in deploy config |
| Natural barge-in | ✅ Old reply cancelled on new speech onset; audio merged when < 8 s written |
| Session reuse (slot recycling) | ✅ Qualified |
| Transcript text alongside audio | ✅ Returned as `response.output_audio.delta` text field |
| Multi-turn dialogue history | ✅ Plugin maintains per-session history |
| Voice selection | Chelsie (default); other voices not qualified on this package |
| Vision / image input | ✗ Not supported by this pipeline |
| Tool calls / function calling | ✗ Not exposed by this pipeline |
| AMD GPU, Ascend NPU, Intel GPU | Not qualified |

For the full Realtime API reference, see
[`docs/serving/realtime_duplex_api.md`](../../docs/serving/realtime_duplex_api.md).

## Qualification evidence

**Hardware:** 2× NVIDIA H100 80 GB HBM3 (NVLink), stage-0 on GPU 0 / stages 1–2 on GPU 1.
**Container:** `docker.xuanyuan.run/vllm/vllm-omni:v0.35.0rc1`
(ID `sha256:58037efd97f90bb164e626add16a36e4333b058de062a0cb15d98d51737917f5`).
**Commit:** `b98ab29578b56a2e07850cd08d31b94445350e30`
**Deploy config:** `vllm_omni/deploy/sophon_realtime_v2.yaml` (default, unmodified).
**Weights:** `adventists-ai/Sophon-Realtime-v2-29B` at HF `15ec51a36e4dc9292c9c81df40198e2ed92f8e7c`,
local copy SHA-256-verified file by file.

Stage weights loaded in 2.47 s (Stage 1) / 19.10 s (Stage 0) / 0.19 s (Stage 2)
from local NVMe. Network filesystem (JuiceFS) loading took 641 s for Stage 1
and hit the 720 s timeout before Stage 0 finished — use a local path in
production.

**Single-session (warm):** first audio after commit 0.127–0.134 s.

**Concurrent two-session:** public response overlap 12.083 s; first audio 0.128 s
(session A) / 0.288 s (session B).

**Barge-in:** old reply cancelled after 0.08 s of audio written; new audio onset
merged 59 520 input samples from prior speech; new reply started normally.

**Admission:** `resource_exhausted` (retryable) on a third concurrent session;
slot reuse after close confirmed.

**PCM integrity:** all eight qualified WS sessions had audio PCM byte-identical
to the per-request decoder output; every Stage 2 output used `RequestOutputKind.DELTA`.

**Playback continuity (worst-case longest stall, WS arrival timestamps):**

| Scenario | This commit | Prior baseline (single-segment) |
| -------- | ----------- | -------------------------------- |
| warm serial | 0.968 s | 12.645 s |
| warm serial B | 1.090 s | 6.564 s |
| concurrent A | 1.078 s | 11.107 s |
| concurrent B | 1.072 s | 12.322 s |
| slot reuse | 0.994 s | 11.850 s |
| barge-in new reply | 0.850 s | 9.492 s |

Remaining stall is Thinker wait time (3.9–8.0 s elapsed) during which no audio
is buffered and playback is uninterrupted by definition. The segment boundary
itself contributes 0 s.

Cold-start first audio was 15.0 s at the qualified revision, down from 27.9 s
at the pre-warmup baseline. The Talker's code predictor now compiles its
frame-local graphs during stage startup via the `capture_auxiliary_graphs`
worker hook (startup logs print `code_predictor: warmup done for buckets
[1, 4]` before `/health` turns ready), so the residual cold cost is first-request
Stage 0 prefill rather than JIT compilation. Startup also warms both bucket
batch sizes with unmarked tensor clones, so recycled `_bucket_pos_ids` never
carry `mark_dynamic` tags into serving (`afe080907` additionally makes slot
recycling skip not-yet-ready eager MTP rows instead of crashing Stage 1).
