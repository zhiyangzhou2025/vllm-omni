# Duopra (Audio)

[Chechen123/Duopra](https://huggingface.co/Chechen123/Duopra) is a full-duplex
model built on Realtime-Venus-Audio. Use this recipe to stream speech and
change the business tools visible to the model without reopening the session.
See the [official demo](https://github.com/cyChen2003/duopra) and the shared
[Realtime duplex API](../../docs/serving/realtime_duplex_api.md). This recipe
uses the vLLM-Omni Realtime protocol, not the official demo's WebSocket format.

| Contract | Qualified configuration |
| --- | --- |
| Endpoint | `/v1/realtime?duplex=1` |
| Media | 16 kHz mono PCM16 input; text and 24 kHz PCM16 output |
| Tool transport | `delegate` actions and `function_call_output` results |
| Hardware | 1× NVIDIA A100/H100 80 GB; interconnect not recorded |
| Profile | CUDA eager: Thinker on GPU 0, Talker and one Code2Wav replica on GPU 1 |
| Scope | One voiced session; no concurrency, long-session, offline, or other backend qualification |

## Serve

Use the merged `Chechen123/Duopra` checkpoint with its bundled assets. The
checkpoint declares the same architecture as MiniCPM-o 4.5, so select Duopra
explicitly. Run from the vLLM-Omni repository root using an installation that
contains the Duopra pipeline:

```bash
hf download Chechen123/Duopra --local-dir ./Duopra
vllm serve ./Duopra --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/duopra.yaml --served-model-name duopra \
  --host 127.0.0.1 --port 8091
```

The shipped YAML inherits the Realtime-Venus defaults. The run reported below
used a local overlay: `max_sessions: 2`, Stage 0/1/2 devices `0/1/1`, eager on
all three stages, and 3 GiB/1 GiB KV budgets for Stage 0/1. Stage 0 used an
8192-token context. The software environment was Python 3.12.3 and vLLM 0.34.0
with the Duopra integration from the vLLM-Omni RC1 maintenance branch.

## Tool execution

Open the session with `session.tools` set to the single `delegate` function
and `session.extra_body.auto_response` set to `true` for audio-driven input.
Add `session.extra_body.duopra_tools` to the opening `session.update` to send
schemas with the first media unit. Use the same field in a later
`session.update` to replace the list. For example, on an open `DuplexClient`:

```python
await client.send({
    "type": "session.update",
    "session": {"extra_body": {"duopra_tools": [{
        "name": "inventory.lookup",
        "description": "Look up stock for a product.",
        "parameters": {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
        },
    }]}},
})
```

Omit the field to keep the list or pass `[]` to clear it. The latest list is
sent with the next media unit; `session.updated` acknowledges configuration,
not model consumption. Lists may contain up to eight tools with unique names
and optional `returns` objects. The observation is limited to 24 KiB and 4096
encoded tokens. Evicted schemas are not reinserted; use
`extra_body.sliding_window_mode: "off"` at session open to disable eviction,
subject to the model's context limit.

`response.function_call_arguments.done` carries the action JSON in
`arguments.question`. Check the tool name and arguments against the current
application allowlist before executing, then return a `function_call_output`
using the Realtime event's `call_id`. Clearing or replacing a schema does not
erase previous observations from the model's context. Keep sending input or
silence while waiting for the model to continue.

## Verification

`curl -fsS http://127.0.0.1:8091/v1/models` should list `duopra`. To check the
model path rather than just the handshake, keep one WebSocket open, send a
spoken tool request, replace the schema with a different tool name, then
repeat the request. In the qualified run, the model called `frostbridge.fx`
first, then `cedarline.fx` after replacement. Both calls requested a conversion
of 150 EUR to USD, and both fixture results were reflected in spoken replies.
Clear with `[]` to check the update ACK. The empty observation was verified in
the CPU contract test, not via a GPU token trace. This run was not a throughput
or memory benchmark.
