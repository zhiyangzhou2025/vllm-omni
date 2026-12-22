# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract tests for the Qwen3-Omni-Duplex Stage 0 duplex plugin."""

import asyncio
import io
import wave
from functools import partial
from types import SimpleNamespace

import numpy as np
import pybase64 as base64
import pytest
import torch
from transformers import WhisperFeatureExtractor
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.engine.duplex.plugin import (
    DuplexRuntimeConfigError,
    load_duplex_plugin,
    validate_duplex_plugin_sampling,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.audio_window import extract_audio_features
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.input import (
    SystemAudioFeatures,
    build_system_prefix,
    load_system_items,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.plugin import (
    DEFAULT_INSTRUCTIONS,
    INPUT_SAMPLE_RATE_HZ,
    WINDOW_STOP_TOKEN_IDS,
    Qwen3OmniDuplexPlugin,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.sampling import (
    closed_window_count,
    window_text_role,
    window_user_activity,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.pipeline import (
    QWEN3_OMNI_DUPLEX_THINKER_PIPELINE,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import (
    AUDIO_WINDOW_PROMPT_TOKENS,
    INPUT_SAMPLES_PER_UNIT,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PLUGIN_PATH = "vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.plugin.Qwen3OmniDuplexPlugin"
# ``<|im_start|>system\nStreaming Omni Conversation.<|im_end|>\n``, encoded by the
# checkpoint tokenizer. Tests pass it in; encoding itself needs the checkpoint.
_DEFAULT_PREFIX = (151644, 8948, 198, 76509, 85225, 50830, 13, 151645, 198)


def _wav_base64(samples: int, *, value: int = 8192, rate: int = INPUT_SAMPLE_RATE_HZ) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.full(samples, value, dtype="<i2").tobytes())
    return base64.b64encode(buffer.getvalue()).decode()


def test_system_items_load_audio_in_order() -> None:
    data = _wav_base64(320)
    items = asyncio.run(
        load_system_items(
            [
                {"type": "text", "text": "literal <audio>"},
                {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
                {"type": "text", "text": "between"},
                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{_wav_base64(640, value=-8192)}"}},
            ],
            model_config=SimpleNamespace(),
        )
    )

    assert len(items) == 4
    assert items[0] == "literal <audio>"
    assert items[2] == "between"
    np.testing.assert_array_equal(items[1], np.full(320, 0.25, dtype=np.float32))
    np.testing.assert_array_equal(items[3], np.full(640, -0.25, dtype=np.float32))


def test_system_items_resample_to_16khz() -> None:
    data = _wav_base64(441, rate=22_050)
    [audio] = asyncio.run(
        load_system_items(
            [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}],
            model_config=SimpleNamespace(),
        )
    )
    assert audio.shape == (320,)
    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio[30:-30], 0.25, atol=1e-3)


def test_system_items_reject_invalid_audio_without_echo() -> None:
    data = "invalid-audio-payload"
    with pytest.raises(DuplexRuntimeConfigError, match=r"system_items\[0\]: unable to load audio") as exc:
        asyncio.run(
            load_system_items(
                [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}],
                model_config=SimpleNamespace(),
            )
        )
    assert exc.value.code == "invalid_system_items"
    assert data not in str(exc.value)


def test_system_items_limit_combined_audio_duration() -> None:
    part = {"type": "input_audio", "input_audio": {"data": _wav_base64(16 * INPUT_SAMPLE_RATE_HZ), "format": "wav"}}
    with pytest.raises(DuplexRuntimeConfigError, match=r"system_items\[1\]: combined audio exceeds 30 seconds"):
        asyncio.run(load_system_items([part, part], model_config=SimpleNamespace()))


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("file:///not-used.wav", r"needs a data or HTTP\(S\) URL"),
        ("https://example.invalid/not-used.wav", "remote audio requires allowed_media_domains and disabled redirects"),
    ],
)
def test_system_items_enforce_audio_url_policy(url: str, message: str) -> None:
    with pytest.raises(DuplexRuntimeConfigError, match=message):
        asyncio.run(
            load_system_items([{"type": "audio_url", "audio_url": {"url": url}}], model_config=SimpleNamespace())
        )


_SYSTEM_TEXT_IDS = {"<|im_start|>system\n": [1, 2], "<|im_end|>\n": [3, 4], "literal <audio>": [5], "tail": [6]}
_SYSTEM_AUDIO_IDS = (151669, 151675, 151670)


def test_system_prefix_counts_whisper_rows_and_preserves_item_order() -> None:
    prefix = build_system_prefix(
        ["literal <audio>", np.zeros(7680, dtype=np.float32), "tail", np.zeros(15360, dtype=np.float32)],
        encode_text=_SYSTEM_TEXT_IDS.__getitem__,
        special_ids={1, 3},
        extract_features=partial(extract_audio_features, WhisperFeatureExtractor(feature_size=128)),
        audio_tokens=_SYSTEM_AUDIO_IDS,
        max_tokens=28,
    )
    start, pad, end = _SYSTEM_AUDIO_IDS
    assert prefix.token_ids == (1, 2, 5, start, *([pad] * 6), end, 6, start, *([pad] * 12), end, 3, 4)
    assert [(item.start, item.stop, item.feature_length) for item in prefix.audio] == [(4, 10, 48), (13, 25, 96)]
    assert [tuple(item.features.shape) for item in prefix.audio] == [(128, 48), (128, 96)]


@pytest.mark.parametrize("token", [1, DUPLEX_TOKENS.unit_start, _SYSTEM_AUDIO_IDS[1]])
def test_system_prefix_rejects_reserved_tokens_in_text(token: int) -> None:
    encode = {**_SYSTEM_TEXT_IDS, "reserved": [token]}
    with pytest.raises(DuplexRuntimeConfigError, match="text contains a reserved token"):
        build_system_prefix(
            ["reserved"],
            encode_text=encode.__getitem__,
            special_ids={1, 3},
            extract_features=partial(extract_audio_features, WhisperFeatureExtractor()),
            audio_tokens=_SYSTEM_AUDIO_IDS,
            max_tokens=32,
        )


def test_system_prefix_budget_counts_audio_boundaries_and_footer() -> None:
    with pytest.raises(DuplexRuntimeConfigError, match="system prefix exceeds the token budget"):
        build_system_prefix(
            [np.zeros(7680, dtype=np.float32)],
            encode_text=_SYSTEM_TEXT_IDS.__getitem__,
            special_ids={1, 3},
            extract_features=partial(extract_audio_features, WhisperFeatureExtractor()),
            audio_tokens=_SYSTEM_AUDIO_IDS,
            max_tokens=11,
        )


def _pcm(samples: int) -> dict[str, object]:
    raw = np.zeros(samples, dtype="<f4").tobytes()
    return {
        "audio": base64.b64encode(raw).decode(),
        "format": "pcm_f32le",
        "sample_rate_hz": INPUT_SAMPLE_RATE_HZ,
    }


def _plan(
    plugin: Qwen3OmniDuplexPlugin,
    payload: object,
    prefix: tuple[int, ...] = _DEFAULT_PREFIX,
    seq: int = 1,
    *,
    request_id: str = "req",
    fence: DuplexFence = DuplexFence(session_id="sess"),
    session_config: dict[str, object] | None = None,
):
    return plugin.plan_append(
        request_id=request_id,
        fence=fence,
        session_config={} if session_config is None else session_config,
        runtime_config={"system_prefix_token_ids": list(prefix)},
        seq=seq,
        turn_seq=1,
        payload=payload,
        final=False,
        sampling_params=SamplingParams(),
    )


def test_pipeline_declares_the_plugin() -> None:
    assert QWEN3_OMNI_DUPLEX_THINKER_PIPELINE.duplex_plugin == _PLUGIN_PATH
    plugin = load_duplex_plugin(_PLUGIN_PATH, lambda *_args: None)
    assert isinstance(plugin, Qwen3OmniDuplexPlugin)
    validate_duplex_plugin_sampling(plugin, sampling_defaults=(SamplingParams(),))


def test_plan_append_reserves_one_exact_window() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)

    plan = _plan(plugin, _pcm(INPUT_SAMPLES_PER_UNIT))

    prompt = plan.prompt
    assert prompt["prompt_token_ids"] == [
        *_DEFAULT_PREFIX,
        *([DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS),
    ]
    duplex = prompt["model_intermediate_buffer"]["duplex"]
    assert duplex["data_plane"] is True
    assert duplex["model_type"] == "qwen3_omni_duplex"
    assert duplex["scheduler_token_budget"] == len(prompt["prompt_token_ids"])
    # The prefix is staged, not spent, until the stage accepts the append.
    assert plugin._submitted_prefix == {}
    plugin.commit_append_plan("req")
    assert plugin._submitted_prefix["req"] == _DEFAULT_PREFIX


def test_system_audio_is_consumed_only_when_the_first_append_is_accepted() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    payload = _pcm(INPUT_SAMPLES_PER_UNIT)
    state = plugin.create_session_state()
    features = torch.ones((128, 48))
    state.system_audio_features = (SystemAudioFeatures(2, 8, features, 48),)

    def plan(seq: int = 1):
        config = plugin.prepare_prompt_config({}, state=state, payload=payload)
        return _plan(plugin, payload, seq=seq, session_config=config).prompt["model_intermediate_buffer"]["duplex"]

    first = plan()
    # 模拟下游拒绝：不调用 commit_append_plan，再规划同一个首窗。
    retry = plan()
    assert first["system_audio_features"] == retry["system_audio_features"] == [(2, 8, features.numpy().tobytes(), 48)]
    assert retry["session_config"] == {}
    assert "system_audio_features" not in retry["runtime_config"]
    assert state.system_audio_features

    plugin.commit_append_plan("req")
    assert state.system_audio_features == ()
    assert "system_audio_features" not in plan(seq=2)


def test_closing_a_session_drops_only_its_unaccepted_system_audio() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    payload = _pcm(INPUT_SAMPLES_PER_UNIT)
    states = []
    for name in ("left", "right"):
        fence = DuplexFence(session_id=name)
        state = plugin.create_session_state()
        state.system_audio_features = (SystemAudioFeatures(2, 8, torch.ones((128, 48)), 48),)
        config = plugin.prepare_prompt_config({}, state=state, payload=payload)
        _plan(
            plugin, payload, request_id=duplex_resource_request_id(fence, "stage0"), fence=fence, session_config=config
        )
        states.append(state)

    plugin._close_session("left")

    assert states[0].system_audio_features == ()
    assert states[1].system_audio_features


@pytest.mark.parametrize("samples", [0, INPUT_SAMPLES_PER_UNIT - 1, INPUT_SAMPLES_PER_UNIT + 1])
def test_plan_append_rejects_any_other_length(samples: int) -> None:
    with pytest.raises(ValueError):
        _plan(Qwen3OmniDuplexPlugin(lambda *_args: None), _pcm(samples))


def _stage_output(token_ids: tuple[int, ...]) -> SimpleNamespace:
    # DELTA output: the step reports one token, the window lives in the
    # cumulative history the Omni output processor attaches.
    completion = SimpleNamespace(token_ids=token_ids[-1:], cumulative_token_ids=token_ids)
    return SimpleNamespace(request_id="req", outputs=[completion])


def test_decide_output_closes_listen_and_speak_on_this_stage() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)

    def decide(token_ids: tuple[int, ...], *, finished: bool = True) -> object:
        return plugin.decide_output(
            stage_id=0,
            final_stage_id=0,
            segment_finished=finished,
            # The orchestrator snapshots only the closing step's token.
            segment_token_ids=token_ids[-1:],
            segment_output_metadata={},
            output=_stage_output(token_ids),
        )

    listen = decide((DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end))
    speak = decide((DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end))
    unfinished = decide((DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end), finished=False)

    assert listen is not None and listen.metadata["duplex_native_decision"] == "listen"
    assert listen.metadata["model_listen"] is True
    assert speak is not None and speak.metadata["duplex_native_decision"] == "speak"
    assert unfinished is None

    # A deployment with a stage after Stage 0 forwards the speak window and still
    # closes the listen window here.
    forwarded = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(DUPLEX_TOKENS.unit_end,),
        segment_output_metadata={},
        output=_stage_output((DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end)),
        streaming_context=SimpleNamespace(),
    )
    kept = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(DUPLEX_TOKENS.unit_end,),
        segment_output_metadata={},
        output=_stage_output((DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end)),
    )
    assert forwarded is None
    assert kept is not None and kept.metadata["duplex_native_decision"] == "listen"


def _decide(plugin: Qwen3OmniDuplexPlugin, token_ids: tuple[int, ...], *, modalities: tuple[str, ...] | None) -> object:
    if modalities is None:
        plugin.__dict__.pop("output_modalities", None)
    else:
        plugin.output_modalities = modalities
    return plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(token_ids[-1],),
        segment_output_metadata={},
        output=_stage_output(token_ids),
    )


def test_text_only_speak_turn_is_not_forwarded_and_stays_locked() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    speak = (DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end)
    later = (DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end, DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.unit_end)

    first = _decide(plugin, speak, modalities=("text",))
    # A live change during the turn does not reopen the Talker. The snapshot
    # taken when the turn opened is what the later window is judged against.
    second = _decide(plugin, later, modalities=("text", "audio"))

    assert first is not None and first.metadata["duplex_native_decision"] == "speak"
    assert second is not None and second.metadata["duplex_native_decision"] == "speak"
    assert plugin._speak_turn_modalities.get("req") == ("text",)
    # A different set is dropped. The same set in another order is kept.
    changed = DuplexSessionConfig(modalities=["text", "audio"], temperature=0.2)
    assert (
        plugin.runtime_config_for_update(changed, {"instructions": None, "duplex_session_key": "req"})["instructions"]
        == DEFAULT_INSTRUCTIONS
    )
    assert changed.modalities == ["text"]
    assert changed.temperature == 0.2
    reordered = DuplexSessionConfig(modalities=["audio", "text"])
    plugin._speak_turn_modalities["req"] = ("text", "audio")
    plugin.runtime_config_for_update(reordered, {"instructions": DEFAULT_INSTRUCTIONS, "duplex_session_key": "req"})
    assert reordered.modalities == ["audio", "text"]


def test_speak_turn_lock_clears_on_turn_eos_and_the_next_turn_can_enable_audio() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    ending = (DUPLEX_TOKENS.speak, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end)
    nxt = (*ending, DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end)

    closed = _decide(plugin, ending, modalities=("text",))
    assert closed is not None
    assert not plugin._speak_turn_modalities
    assert (
        plugin.runtime_config_for_update(
            DuplexSessionConfig(modalities=["audio"]), {"instructions": None, "duplex_session_key": "req"}
        )["instructions"]
        == DEFAULT_INSTRUCTIONS
    )
    forwarded = _decide(plugin, nxt, modalities=("text", "audio"))
    assert forwarded is None
    assert plugin._speak_turn_modalities.get("req") == ("text", "audio")


def test_listen_window_does_not_open_or_clear_the_speak_turn_lock() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    listen = (DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end)

    assert _decide(plugin, listen, modalities=("text",)) is not None
    assert not plugin._speak_turn_modalities

    speak = (DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end)
    assert _decide(plugin, speak, modalities=("text", "audio")) is None
    mid_listen = (*speak, DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end)
    assert _decide(plugin, mid_listen, modalities=("text",)) is not None
    assert plugin._speak_turn_modalities.get("req") == ("text", "audio")


def test_interleaved_sessions_keep_turn_modalities_and_instructions_separate() -> None:
    from vllm_omni.engine.duplex.contracts import duplex_resource_request_id

    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    speak = (DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end)
    ending = (*speak, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end)
    requests = [duplex_resource_request_id(DuplexFence(session_id=name), "stage0") for name in ("one", "two")]
    for request_id, key in zip(requests, ("key-one", "key-two")):
        plugin._request_session_keys[request_id] = key
        plugin._submitted_prefix[request_id] = _DEFAULT_PREFIX

    def decide(request_id: str, tokens: tuple[int, ...], modalities: tuple[str, ...]) -> object:
        plugin.output_modalities = modalities
        output = _stage_output(tokens)
        output.request_id = request_id
        return plugin.decide_output(
            stage_id=0,
            final_stage_id=2,
            segment_finished=True,
            segment_token_ids=tokens[-1:],
            segment_output_metadata={},
            output=output,
        )

    assert decide(requests[0], speak, ("text",)) is not None
    assert decide(requests[1], speak, ("text", "audio")) is None
    assert plugin._speak_turn_modalities == {"key-one": ("text",), "key-two": ("text", "audio")}
    updated = DuplexSessionConfig(modalities=["audio"])
    plugin.runtime_config_for_update(updated, {"instructions": None, "duplex_session_key": "key-one"})
    assert updated.modalities == ["text"]
    updated = DuplexSessionConfig(modalities=["text"])
    plugin.runtime_config_for_update(updated, {"instructions": None, "duplex_session_key": "key-two"})
    assert updated.modalities == ["text", "audio"]
    plugin._submitted_prefix.pop(requests[1])
    plugin._encode_system_prefix = lambda _model, _instructions: (101, 102)
    changed = DuplexSessionConfig(instructions="new prompt")
    runtime = plugin.runtime_config_for_update(changed, {"instructions": None, "duplex_session_key": "key-two"})
    assert changed.instructions == "new prompt"
    assert runtime["system_prefix_token_ids"] == [101, 102]
    locked = DuplexSessionConfig(instructions="new prompt")
    with pytest.raises(DuplexRuntimeConfigError, match="after the first window"):
        plugin.runtime_config_for_update(locked, {"instructions": None, "duplex_session_key": "key-one"})
    plugin._submitted_prefix[requests[1]] = _DEFAULT_PREFIX
    assert decide(requests[0], ending, ("text",)) is not None
    assert decide(requests[1], speak, ("text", "audio")) is None
    plugin.data_plane.close_session("one")
    assert requests[0] not in plugin._submitted_prefix
    assert requests[1] in plugin._submitted_prefix
    assert plugin._speak_turn_modalities == {"key-two": ("text", "audio")}


def test_capabilities_are_resumable_and_audio_only() -> None:
    capabilities = Qwen3OmniDuplexPlugin(lambda *_args: None).capabilities(max_sessions=1)

    assert capabilities.supports_core_resumable_request is True
    assert capabilities.supports_realtime_endpoint is True
    assert capabilities.required_input_modalities == frozenset({"audio"})
    assert capabilities.chunk_period_ms == 480
    assert capabilities.supports_barge_in is False


def test_silence_unit_is_one_window() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)

    payload = plugin.silence_unit_payload()

    assert payload["sample_rate_hz"] == INPUT_SAMPLE_RATE_HZ
    plan = _plan(plugin, payload)
    assert plan.prompt["prompt_token_ids"][-AUDIO_WINDOW_PROMPT_TOKENS:] == [DUPLEX_TOKENS.unit_start] * (
        AUDIO_WINDOW_PROMPT_TOKENS
    )


@pytest.mark.asyncio
async def test_runtime_config_encodes_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (7, 8, 9))

    config = await plugin.prepare_runtime_config(
        DuplexSessionConfig(instructions="Answer briefly."), model_config=object()
    )

    assert config["instructions"] == "Answer briefly."
    assert config["system_prefix_token_ids"] == [7, 8, 9]
    omitted = DuplexSessionConfig()
    omitted_runtime = await plugin.prepare_runtime_config(omitted, model_config=object())
    assert omitted.instructions == DEFAULT_INSTRUCTIONS
    assert omitted_runtime["instructions"] == DEFAULT_INSTRUCTIONS
    plan = _plan(plugin, _pcm(INPUT_SAMPLES_PER_UNIT), prefix=tuple(config["system_prefix_token_ids"]))
    assert plan.prompt["prompt_token_ids"][:3] == [7, 8, 9]


@pytest.mark.asyncio
async def test_runtime_config_rejects_reference_audio_and_keeps_a_locked_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    with pytest.raises(Exception, match="reference audio"):
        await plugin.prepare_runtime_config(DuplexSessionConfig(ref_audio="clip.wav"), model_config=None)

    # Before the prefix is submitted, a real change is re-encoded.
    pending = DuplexSessionConfig(instructions="new", modalities=["text"])
    reencoded = plugin.runtime_config_for_update(pending, {"instructions": DEFAULT_INSTRUCTIONS})
    assert pending.instructions == "new"
    assert reencoded["instructions"] == "new"
    assert reencoded["system_prefix_token_ids"] == [1, 2, 3]

    state = plugin.create_session_state()
    state.context_locked = True
    locked = DuplexSessionConfig(instructions="newer", modalities=["text"])
    with pytest.raises(DuplexRuntimeConfigError, match="after the first window"):
        await plugin.prepare_session_update(
            locked, reencoded, previous=pending, payload={"instructions": "newer"}, state=state
        )

    echo = DuplexSessionConfig(instructions="new", modalities=["audio"])
    await plugin.prepare_session_update(echo, reencoded, previous=pending, payload={}, state=state)
    assert echo.instructions == "new"
    assert echo.modalities == ["audio"]


# The deployed merged checkpoint's ``talker_config.speaker_id``.
_SPEAKER_ROWS = {"chelsie": 2301, "ethan": 2302, "aiden": 2303}


def _model_config(speakers: dict[str, int] | None = _SPEAKER_ROWS) -> SimpleNamespace:
    """Stage 0's model config: the full Omni config, carrying the Talker's table."""
    talker_config = SimpleNamespace() if speakers is None else SimpleNamespace(speaker_id=speakers)
    return SimpleNamespace(hf_config=SimpleNamespace(talker_config=talker_config))


@pytest.mark.asyncio
async def test_runtime_config_resolves_the_voice_the_session_asks_for(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    runtime = await plugin.prepare_runtime_config(DuplexSessionConfig(voice=" Aiden "), model_config=_model_config())

    # The checkpoint's rows are keyed by the lowercase name.
    assert runtime["voice"] == "aiden"


@pytest.mark.asyncio
async def test_runtime_config_leaves_the_default_voice_to_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    for asked in (None, "", "   "):
        runtime = await plugin.prepare_runtime_config(DuplexSessionConfig(voice=asked), model_config=_model_config())
        assert runtime["voice"] is None


@pytest.mark.asyncio
async def test_runtime_config_refuses_a_voice_the_checkpoint_does_not_declare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    with pytest.raises(DuplexRuntimeConfigError) as rejected:
        await plugin.prepare_runtime_config(DuplexSessionConfig(voice="alloy"), model_config=_model_config())

    assert rejected.value.code == "invalid_speaker"
    assert "aiden, chelsie, ethan" in str(rejected.value)


@pytest.mark.asyncio
async def test_clone_needs_a_voice_reference_in_the_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    with pytest.raises(DuplexRuntimeConfigError) as rejected:
        await plugin.prepare_runtime_config(DuplexSessionConfig(voice="clone"), model_config=_model_config())

    assert rejected.value.code == "invalid_speaker"
    # The name is valid only with a Voice Reference audio behind it, so a session
    # whose system prompt carries none is refused at open.
    assert str(rejected.value) == (
        "Qwen3-Omni-Duplex voice 'clone' requires a Voice Reference audio in the system prompt, "
        "but the system prompt has none"
    )


def test_clone_resolves_once_the_system_prompt_carries_audio() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    plugin._load_supported_speakers(_model_config())

    # The reference resolves ``clone`` to its reserved row as a protocol
    # constant, so the checkpoint need not declare it in ``speaker_id``.
    assert plugin._resolve_voice(" Clone ", system_audio_count=1) == "clone"
    assert "clone" not in plugin._supported_speakers


def _system_items_model(monkeypatch, plugin):
    model = _model_config()
    model.max_model_len = 8192
    start, pad, end = _SYSTEM_AUDIO_IDS
    model.hf_config.thinker_config = SimpleNamespace(
        audio_start_token_id=start, audio_token_id=pad, audio_end_token_id=end
    )
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: _SYSTEM_TEXT_IDS[text], all_special_ids=[1, 3])
    monkeypatch.setattr(plugin, "_tokenizer", lambda _: tokenizer)
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize(("voice", "expected_voice"), [(None, None), (" AIDEN ", "aiden"), ("clone", "clone")])
async def test_realtime_system_items_prepare_the_first_window(monkeypatch, voice, expected_voice) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    model = _system_items_model(monkeypatch, plugin)
    extractor = WhisperFeatureExtractor(feature_size=128)
    monkeypatch.setattr(
        "vllm.transformers_utils.processor.cached_processor_from_config",
        lambda _: SimpleNamespace(feature_extractor=extractor),
    )
    data = _wav_base64(7680)
    config = DuplexSessionConfig.from_realtime(
        {
            "voice": voice,
            "extra_body": {
                "system_items": [
                    {"type": "text", "text": "literal <audio>"},
                    {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
                    {"type": "text", "text": "tail"},
                ]
            },
        }
    )
    runtime, state = await plugin.prepare_session(config, model_config=model)
    start, pad, end = _SYSTEM_AUDIO_IDS
    prefix = [1, 2, 5, start, *([pad] * 6), end, 6, 3, 4]
    assert runtime["system_prefix_token_ids"] == prefix
    assert runtime["system_audio_spans"] == [[4, 10]]
    assert runtime["voice"] == expected_voice
    assert "system_items" not in config.extra_body
    assert "extra_body" not in config.extra_body["realtime_session_payload"]

    payload = _pcm(INPUT_SAMPLES_PER_UNIT)
    plan = plugin.plan_append(
        request_id="req",
        fence=DuplexFence(session_id="sess"),
        session_config=plugin.prepare_prompt_config(config.extra_body, state=state, payload=payload),
        runtime_config=runtime,
        seq=1,
        turn_seq=1,
        payload=payload,
        final=False,
        sampling_params=SamplingParams(),
    )
    assert plan.prompt["prompt_token_ids"][: len(prefix)] == prefix
    duplex = plan.prompt["model_intermediate_buffer"]["duplex"]
    [(left, right, features, length)] = duplex.pop("system_audio_features")
    assert (left, right, length) == (4, 10, 48)
    assert len(features) == 128 * 48 * 4
    assert data not in repr(duplex)
    plugin.commit_append_plan("req")
    assert not state.system_audio_features
    changed = plugin.runtime_config_for_update(DuplexSessionConfig(voice="clone"), runtime)
    assert changed["voice"] == "clone"


@pytest.mark.asyncio
async def test_explicit_empty_system_items_lock_the_empty_system_block(monkeypatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    model = _system_items_model(monkeypatch, plugin)
    runtime, state = await plugin.prepare_session(
        DuplexSessionConfig.from_realtime({"extra_body": {"system_items": []}}), model_config=model
    )
    assert runtime["system_prefix_token_ids"] == [1, 2, 3, 4]
    assert runtime["system_audio_spans"] == []
    assert not state.system_audio_features
    state.context_locked = True
    for payload in ({"instructions": "new"}, {"extra_body": {"system_items": []}}):
        with pytest.raises(DuplexRuntimeConfigError, match="after the first window"):
            await plugin.prepare_session_update(
                DuplexSessionConfig.from_realtime(payload),
                runtime,
                previous=DuplexSessionConfig(),
                payload=payload,
                state=state,
            )
    with pytest.raises(DuplexRuntimeConfigError, match="requires a Voice Reference"):
        plugin.runtime_config_for_update(DuplexSessionConfig(voice="clone"), runtime)


@pytest.mark.asyncio
async def test_system_prompt_update_stages_audio_and_validates_voice(monkeypatch) -> None:
    from copy import deepcopy

    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    model = _system_items_model(monkeypatch, plugin)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda *_: (7, 8, 9))
    monkeypatch.setattr(
        "vllm.transformers_utils.processor.cached_processor_from_config",
        lambda _: SimpleNamespace(feature_extractor=WhisperFeatureExtractor(feature_size=128)),
    )
    config = DuplexSessionConfig(instructions="original")
    runtime, state = await plugin.prepare_session(config, model_config=model)

    async def prepare(payload):
        candidate = deepcopy(config)
        candidate.apply_realtime_update(payload)
        updated, install = await plugin.prepare_session_update(
            candidate, runtime, previous=config, payload=payload, state=state
        )
        return candidate, updated, install

    data = _wav_base64(7680)
    config, runtime, install = await prepare(
        {
            "voice": "clone",
            "extra_body": {
                "system_items": [
                    {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
                ]
            },
        }
    )
    assert not state.system_audio_features
    assert "system_items" not in config.extra_body
    assert runtime["system_audio_spans"] == [[3, 9]]
    assert install is not None
    install()
    assert len(state.system_audio_features) == 1
    with pytest.raises(DuplexRuntimeConfigError, match="requires a Voice Reference"):
        await prepare({"instructions": DEFAULT_INSTRUCTIONS})
    assert len(state.system_audio_features) == 1

    _, updated, clear = await prepare({"instructions": DEFAULT_INSTRUCTIONS, "voice": None})
    assert "system_audio_spans" not in updated
    assert updated["system_prefix_token_ids"] == [7, 8, 9]
    assert len(state.system_audio_features) == 1
    assert clear is not None
    clear()
    assert not state.system_audio_features


@pytest.mark.asyncio
async def test_system_items_conflict_with_instructions() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    with pytest.raises(DuplexRuntimeConfigError, match="cannot be combined with instructions") as exc:
        await plugin.prepare_session(
            DuplexSessionConfig(instructions="new", extra_body={"system_items": []}), model_config=None
        )
    assert exc.value.code == "invalid_system_items"


@pytest.mark.asyncio
async def test_a_checkpoint_without_a_speaker_table_cannot_take_a_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda model_config, instructions: (1, 2, 3))

    with pytest.raises(DuplexRuntimeConfigError) as rejected:
        await plugin.prepare_runtime_config(DuplexSessionConfig(voice="ethan"), model_config=_model_config(None))

    assert rejected.value.code == "invalid_speaker"
    # The reference asks every name, ``clone`` included, for a non-empty
    # ``talker_config.speaker_id`` mapping before it resolves one.
    with pytest.raises(DuplexRuntimeConfigError) as cloned:
        plugin._resolve_voice("clone", system_audio_count=1)
    assert "declares no talker_config.speaker_id" in str(cloned.value)


def test_a_voice_update_selects_the_voice_the_next_turn_opens_with() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    plugin._load_supported_speakers(_model_config())
    current = {"instructions": DEFAULT_INSTRUCTIONS, "voice": "ethan", "duplex_session_key": "key"}

    changed = plugin.runtime_config_for_update(DuplexSessionConfig(voice="CHELSIE"), current)
    assert changed["voice"] == "chelsie"
    # The update carries the voice in use unless it names another one, and an
    # explicit clear removes it so the next turn opens on the default.
    kept = plugin.runtime_config_for_update(DuplexSessionConfig(voice="chelsie"), current)
    assert kept["voice"] == "chelsie"
    cleared = plugin.runtime_config_for_update(DuplexSessionConfig(voice=None), {**current, "voice": "chelsie"})
    assert cleared["voice"] is None
    with pytest.raises(DuplexRuntimeConfigError) as rejected:
        plugin.runtime_config_for_update(DuplexSessionConfig(voice="alloy"), current)
    assert rejected.value.code == "invalid_speaker"
    # ``clone`` goes through the same gate on the update path: with no system
    # audio to back the name it is refused there too.
    with pytest.raises(DuplexRuntimeConfigError) as cloned:
        plugin.runtime_config_for_update(DuplexSessionConfig(voice="clone"), current)
    assert cloned.value.code == "invalid_speaker"


def test_later_appends_reserve_the_unit_end_slot() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    first = _plan(plugin, _pcm(INPUT_SAMPLES_PER_UNIT))
    plugin.commit_append_plan("req")

    # The slot is reserved from the sequence number, and the token in it is the
    # literal the scheduler dropped, so nothing has to be carried over.
    second = _plan(plugin, plugin.silence_unit_payload(), seq=2)

    window = [DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS
    assert first.prompt["prompt_token_ids"] == [*_DEFAULT_PREFIX, *window]
    # Every window stops on unit_end, so the one slot the previous window leaves
    # behind always holds that token.
    assert second.prompt["prompt_token_ids"] == [DUPLEX_TOKENS.unit_end, *window]
    assert second.prompt["model_intermediate_buffer"]["duplex"]["scheduler_token_budget"] == 1 + len(window)


def test_window_sampling_stops_on_the_protocol_tokens() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)

    (params,) = plugin.configure_sampling_params(runtime_config={}, defaults=(SamplingParams(temperature=0.0),))

    assert params.max_tokens == 16
    assert params.stop_token_ids == list(WINDOW_STOP_TOKEN_IDS)
    assert params.stop_token_ids == [DUPLEX_TOKENS.unit_end]
    # Neither listen nor turn_eos stops the request: the protocol samples one of
    # them and then constrains the next step to unit_end, which is the stop.
    assert DUPLEX_TOKENS.listen not in params.stop_token_ids
    assert DUPLEX_TOKENS.turn_eos not in params.stop_token_ids
    assert DUPLEX_TOKENS.chunk_eos not in params.stop_token_ids
    assert params.temperature == 0.0
    # The whole session is one resumable request, so cumulative output would
    # resend every earlier window's text on every step.
    assert params.output_kind == RequestOutputKind.DELTA

    # The window budget is Stage 0's. A later stage keeps the budget its pipeline
    # declared and only shares the output kind.
    stage0, stage1 = plugin.configure_sampling_params(
        runtime_config={}, defaults=(SamplingParams(temperature=0.0), SamplingParams(max_tokens=6))
    )
    assert stage1.max_tokens == 6
    assert not stage1.stop_token_ids
    assert stage1.output_kind == RequestOutputKind.DELTA


def test_a_window_is_dated_by_the_unit_ends_before_it() -> None:
    # Window k carries the audio of [k * 480 ms, (k + 1) * 480 ms), so the
    # count of closed windows is also the index of the one being decoded.
    assert closed_window_count([]) == 0
    assert closed_window_count([DUPLEX_TOKENS.speak, 100]) == 0
    assert closed_window_count([DUPLEX_TOKENS.speak, DUPLEX_TOKENS.unit_end]) == 1
    assert closed_window_count([DUPLEX_TOKENS.unit_end, DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end]) == 2


def test_text_belongs_to_whichever_phase_opened_it() -> None:
    assert window_text_role([DUPLEX_TOKENS.asr, 100]) == "user"
    assert window_text_role([DUPLEX_TOKENS.asr, 100, DUPLEX_TOKENS.asr_eos, DUPLEX_TOKENS.speak, 101]) == "assistant"
    # A protocol token is nobody's words.
    assert window_text_role([DUPLEX_TOKENS.asr, 100, DUPLEX_TOKENS.asr_eos]) is None
    assert window_text_role([]) is None


def test_only_an_activity_window_carries_a_user_activity_verdict() -> None:
    # The activity phase forces idle/non_idle before anything else, so the
    # verdict is the window's opening token.
    assert window_user_activity([DUPLEX_TOKENS.non_idle, DUPLEX_TOKENS.speak]) == "non_idle"
    assert window_user_activity([DUPLEX_TOKENS.idle, DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end]) == "idle"
    # transcript opens on asr, none opens on the control token.
    assert window_user_activity([DUPLEX_TOKENS.asr, 100]) is None
    assert window_user_activity([DUPLEX_TOKENS.speak, 100]) is None


def test_an_earlier_window_does_not_lend_its_verdict_to_the_next() -> None:
    closed = [DUPLEX_TOKENS.non_idle, DUPLEX_TOKENS.speak, DUPLEX_TOKENS.unit_end]

    # The closing step still reads its own window, not the empty slice after it.
    assert window_user_activity(closed) == "non_idle"
    assert window_user_activity([*closed, DUPLEX_TOKENS.idle]) == "idle"
