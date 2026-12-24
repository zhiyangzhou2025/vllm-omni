# DuplexJev audio understanding — NVIDIA GPUs

Serve DuplexJev as a standalone audio-to-text model. The service accepts a complete audio input and can stream the generated text. It does not assemble a Sophon-Realtime session, choose when to take the turn, or synthesize audio.

## Supported model contract

| Task | Input | Output |
| ---- | ----- | ------ |
| Speech understanding | Text prompt and one mono 16 kHz WAV in the profiled request | Text, either a complete response or a stream of text deltas |
| Turn classification | Audio and a prompt asking for a one-token decision | The sampled token and, when requested, its logprob and top alternatives; interpretation and thresholds are caller-owned |

Both tasks use [`POST /v1/chat/completions`](../../docs/serving/chat_completions_api.md). Use `modalities: ["text"]`. Send the WAV as `input_audio`, and include a single `<|audio|>` in the text part at the position the prompt expects. Text streaming does not accept incremental WAV input.

## Checkpoints and hardware

| Checkpoint | Local directory passed to `vllm serve` | Profile |
| ---------- | ------------------------------------- | ------- |
| [DuplexJev-4B-Para v1.4](https://huggingface.co/adventists-ai/DuplexJev-4B-Para/tree/a0aea2e705b2503695d61629f543d0fc9d30f8a7) | `DuplexJev-4B-Para/` | 1 × NVIDIA H100 80 GB HBM3, TP1, BF16 eager |
| [Sophon-Realtime-v2-29B thinker](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/tree/15ec51a36e4dc9292c9c81df40198e2ed92f8e7c/thinker) | `Sophon-Realtime-v2-29B/thinker/` | 4 × NVIDIA H100 80 GB HBM3 in one NVLink node, TP4, BF16 eager |

The second row covers only the audio-only 27B DuplexJev thinker carried in the Sophon package, not the whole package or a vision checkpoint. The profiles were exercised in the Omni RC1 environment with Ubuntu 24.04.3, Python 3.12.3, NVIDIA driver 580.105.08, vLLM 0.35.0, Transformers 5.22.0 and PyTorch 2.14.0+cu132. Use an Omni checkout containing the native DuplexJev registration and Chat logprob forwarding; the release container by itself does not include these changes.

Upstream: [DuplexJev](https://github.com/adventists-ai/duplexjev). No external vLLM plugin is needed for the Omni service.

## Serve

Set `CHECKPOINTS` to the parent directory containing the downloaded checkpoints. Both commands below use the same official cowork chat template from the pinned Sophon package. For 4B, only the template file is needed from that package. Explicitly select string content format; automatic format selection does not render the mixed audio and text request for this template.

```bash
export CHECKPOINTS=/path/to/checkpoints
export COWORK="$CHECKPOINTS/Sophon-Realtime-v2-29B/thinker/chat_template_cowork.jinja"
```

### 4B-Para — one H100

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$CHECKPOINTS/DuplexJev-4B-Para" \
  --omni --host 127.0.0.1 --port 8890 --served-model-name duplexjev \
  --gpu-memory-utilization 0.20 \
  --chat-template "$COWORK" --chat-template-content-format string
```

### 27B thinker — four H100s

Save this profile as `duplexjev-tp4.yaml`. The 160,000-sample setting is an audio profiling length, not a validated maximum request duration.

```yaml
async_chunk: false
stages:
  - stage_id: 0
    devices: "0,1,2,3"
    tensor_parallel_size: 4
    distributed_executor_backend: mp
    dtype: bfloat16
    enforce_eager: true
    enable_prefix_caching: false
    gpu_memory_utilization: 0.25
    max_model_len: 4096
    max_num_seqs: 2
    mm_processor_cache_gb: 0
    limit_mm_per_prompt:
      audio:
        count: 1
        length: 160000
```

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_NVLS_ENABLE=0 \
  vllm serve "$CHECKPOINTS/Sophon-Realtime-v2-29B/thinker" \
  --omni --host 127.0.0.1 --port 8890 --served-model-name duplexjev \
  --deploy-config duplexjev-tp4.yaml \
  --chat-template "$COWORK" --chat-template-content-format string
```

The TP4 test disabled NVLS after the test environment reported a multicast initialization error. This is not a model requirement.

## Verify audio-to-text

From the repository root, run this against either profile:

```bash
python3 -I - tests/assets/semantic_vad/complete.wav <<'PY'
import base64
import json
import sys
import urllib.request
from pathlib import Path

wav = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
body = {
    "model": "duplexjev",
    "modalities": ["text"],
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}},
        {"type": "text", "text": "<|audio|>\nTranscribe exactly what the user said."},
    ]}],
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    "http://127.0.0.1:8890/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
PY
```

The fixture is a Chinese utterance that begins with `不用帮我叫车了`. The exact punctuation can differ between checkpoints.

### Turn decisions and streaming

Use a turn prompt in the same text part, for example:

```text
The user said: <|audio|>

Question: Has the user finished speaking?

Options:
A. just a backchannel, not taking the turn
B. not finished, still talking
C. finished, the assistant can reply
D. hesitating or asking to wait

Answer with only the letter of the correct option.
```

Set `max_tokens: 1`, `logprobs: true` and `top_logprobs: 20`. Use `choices[0].logprobs.content[0]` for the selected token and alternatives; do not pass `sampling_params_list`. With the prompt above and `complete.wav`, both tested checkpoints returned `C`. This is a smoke test, not a classification-quality assessment.

For streaming transcription, set `stream: true` and concatenate the nonempty `choices[0].delta.content` fields from the SSE stream until `[DONE]`.

### Continue an assistant prefix

For the official cowork template, follow the user message with an assistant message and set `add_generation_prompt: false` at the request level. Use one of these template options, not both:

| `chat_template_kwargs` | Last assistant message | Where generation starts |
| ---------------------- | ---------------------- | ---------------------- |
| `{"enable_thinking": true, "prefill_think": true}` | Set `reasoning` to the partial thought and `content` to `""`. | Inside the open think block |
| `{"enable_thinking": false, "prefill_last": true}` | Set `reasoning` to the desired thought block (for example, `[think-level: 0]`) and `content` to the text already emitted. | After the existing answer prefix |

The service returns newly generated tokens. The caller owns the prefix and any state needed to continue it on later calls.

## Qualification and limits

| Feature | Status |
| ------- | ------ |
| Audio understanding | Four non-streaming requests per profile (turn classification and transcription on `complete.wav` and `short_pause.wav`) matched the upstream vLLM implementation in prompt token IDs, generated token IDs and generated text. |
| [Chat logprobs and text streaming](../../docs/serving/chat_completions_api.md) | Top-20 logprobs matched the upstream reference for both decision inputs. Serial and two concurrent text streams matched the respective non-streaming transcriptions. |
| Cowork assistant prefixes | Both prefill modes matched the official template's prompt token IDs on both profiles and produced continuation tokens. This does not compare continuation quality. |
| Memory | Model-load logs reported 7.92 GiB on the 4B profile and 13.52 GiB per rank on the 27B profile. These are allocations at model load, not peak HBM or minimum VRAM. |
| Other configurations | Single-GPU 27B, quantization, CUDA graphs, longer or multiple audio inputs over HTTP, other accelerators, and production concurrency capacity were not qualified. |
| Other modalities and services | Vision, TTS, live audio input and full-duplex Realtime are outside this profile. |
