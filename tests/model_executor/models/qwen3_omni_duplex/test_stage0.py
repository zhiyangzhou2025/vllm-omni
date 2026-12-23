# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.talker_row import audio_row_mask, restore_talker_rows
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import (
    AUDIO_WINDOW_PROMPT_TOKENS,
    TOOL_BLOCK_END,
    TOOL_BLOCK_NEWLINE,
    TOOL_BLOCK_START,
    build_audio_window_prompt,
    plan_history_trim,
    trimmed_prompt_tokens,
    window_prompt_layout,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS
from vllm_omni.model_executor.stage_input_processors.qwen3_omni_duplex import thinker2talker


def test_audio_window_reserves_exact_thinker_tokens() -> None:
    prompt = build_audio_window_prompt(
        request_id="request",
        fence=DuplexFence(session_id="session", epoch=0, turn_id=1),
        session_config={},
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload={"audio": b"pcm"},
        final=False,
    )

    assert prompt["prompt_token_ids"] == [DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS
    assert len(prompt["prompt_token_ids"]) == 9
    duplex = prompt["model_intermediate_buffer"]["duplex"]
    assert duplex["audio_tokens_per_unit"] == 6
    assert duplex["input_samples_per_unit"] == 7680
    assert duplex["scheduler_token_budget"] == 9


def _window(*body: int) -> list[int]:
    return [DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS + [*body, DUPLEX_TOKENS.unit_end]


def test_history_trim_selects_closed_turn_and_aligned_prefix() -> None:
    tokens = []
    for _ in range(4):
        tokens.extend(_window())
    tokens.extend(_window(DUPLEX_TOKENS.speak, *([100] * 8), DUPLEX_TOKENS.turn_eos))
    tokens.extend(_window())
    tokens.extend(_window())

    plan = plan_history_trim(
        tokens,
        prefix_tokens=0,
        block_size=10,
        required_tokens=40,
        target_tokens=70,
    )

    assert plan is not None
    assert (plan.removed_tokens, plan.removed_windows) == (70, 6)


_TOOL_BLOCK = [TOOL_BLOCK_START, 14172, TOOL_BLOCK_NEWLINE, 500, 501, TOOL_BLOCK_END, TOOL_BLOCK_NEWLINE]
_US = [DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS


def test_history_trim_counts_a_tool_block_with_the_window_it_precedes() -> None:
    tokens = [*_window(), *_TOOL_BLOCK, *_window(), *_window()]

    plan = plan_history_trim(tokens, prefix_tokens=0, block_size=1, required_tokens=1, target_tokens=27)

    assert plan is not None
    assert (plan.removed_tokens, plan.removed_windows) == (27, 2)


def test_trimmed_prompt_tokens_matches_fixed_windows_and_adds_tool_blocks() -> None:
    plain = list(range(9)) + _US + [DUPLEX_TOKENS.unit_end] + _US + [DUPLEX_TOKENS.unit_end] + _US
    assert trimmed_prompt_tokens(plain, prefix_tokens=9, windows=1) == 10
    assert trimmed_prompt_tokens(plain, prefix_tokens=9, windows=2) == 20
    with_tool = list(range(9)) + _US + [DUPLEX_TOKENS.unit_end, *_TOOL_BLOCK] + _US + [DUPLEX_TOKENS.unit_end] + _US
    assert window_prompt_layout(with_tool, prefix_tokens=9, windows=3) == [(0, 0), (1, 7), (1, 0)]
    assert trimmed_prompt_tokens(with_tool, prefix_tokens=9, windows=2) == 27
    with pytest.raises(ValueError, match="tool block"):
        window_prompt_layout(with_tool[:24], prefix_tokens=9, windows=2)


def _talker_buffer(output: SimpleNamespace) -> dict:
    context = SimpleNamespace(
        bridge_states={"duplex": {"runtime_config": {"system_prefix_token_ids": list(range(9))}}}
    )
    return thinker2talker([output], _streaming_context=context)[0]["model_intermediate_buffer"]


def _thinker_output(token_ids: list[int], prompt: list[int], n_rows: int, **markers: int) -> SimpleNamespace:
    rows = torch.arange(n_rows * 2, dtype=torch.float32).reshape(n_rows, 2)
    multimodal = {
        **{key: torch.tensor([value]) for key, value in markers.items()},
        "hidden_states": {"layers": {0: rows.clone(), 24: rows.clone()}},
        "embed": {"tts_bos": rows[:1], "tts_eos": rows[:1], "tts_pad": rows[:1]},
    }
    return SimpleNamespace(
        outputs=[SimpleNamespace(cumulative_token_ids=token_ids, multimodal_output=multimodal)],
        multimodal_output=multimodal,
        prompt_token_ids=prompt,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_turn_history_round_trips_as_bytes(dtype: torch.dtype) -> None:
    import msgspec

    window = [DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.unit_end]
    output = _thinker_output(window, list(range(9)) + _US, 20)
    layers = output.multimodal_output["hidden_states"]["layers"]
    layers[0] = layers[0].to(dtype)
    layers[24] = -layers[24].to(dtype)
    buffer = msgspec.msgpack.decode(msgspec.msgpack.encode(_talker_buffer(output)))
    assert isinstance(buffer["embed"]["prefill"]["data"], bytes)
    assert isinstance(buffer["hidden_states"]["output"]["data"], bytes)
    assert isinstance(buffer["embed"]["tts_bos"], list)

    restore_talker_rows(buffer)
    restore_talker_rows(buffer)
    for actual, expected in [
        (buffer["embed"]["prefill"], layers[0]),
        (buffer["hidden_states"]["output"], layers[24][:18]),
    ]:
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(buffer["embed"]["tts_bos"], output.multimodal_output["embed"]["tts_bos"])


def test_thinker2talker_keeps_tool_block_rows_out_of_the_talker_context() -> None:
    prefix = list(range(9))
    first = [DUPLEX_TOKENS.speak, DUPLEX_TOKENS.launch, 100, DUPLEX_TOKENS.unit_end]
    second = [DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    prompt = prefix + _US + [DUPLEX_TOKENS.unit_end, *_TOOL_BLOCK] + _US
    output = _thinker_output(first + second, prompt, 41)

    buffer = _talker_buffer(output)

    talker_prompt = prefix + _US + [DUPLEX_TOKENS.unit_end] + _US
    assert buffer["ids"]["prompt"] == talker_prompt
    context_rows = [*range(18), 21, *range(29, 38)]
    rows = torch.arange(41 * 2, dtype=torch.float32).reshape(41, 2)
    restore_talker_rows(buffer)
    assert torch.equal(buffer["hidden_states"]["output"], rows[context_rows])
    assert torch.equal(buffer["embed"]["prefill"], rows[[*context_rows, 38, 39, 40]])
    assert int(audio_row_mask(torch.tensor(talker_prompt)).sum()) == 12


def test_thinker2talker_trims_a_window_whose_successor_carries_a_tool_block() -> None:
    prefix = list(range(9))
    windows = [
        [DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end],
        [DUPLEX_TOKENS.listen, DUPLEX_TOKENS.unit_end],
        [DUPLEX_TOKENS.speak, 102, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end],
    ]
    prompt = prefix + _US + [DUPLEX_TOKENS.unit_end, *_TOOL_BLOCK] + _US + [DUPLEX_TOKENS.unit_end] + _US
    output = _thinker_output(sum(windows, []), prompt, 9 + 16 + 1 + 10 + 3, duplex_trimmed_windows=1)

    buffer = _talker_buffer(output)

    assert output.prompt_token_ids == prefix + _TOOL_BLOCK + _US + [DUPLEX_TOKENS.unit_end] + _US
    assert buffer["ids"]["prompt"] == prefix + _US + [DUPLEX_TOKENS.unit_end] + _US


def test_history_trim_does_not_cut_open_turn() -> None:
    tokens = []
    for _ in range(4):
        tokens.extend(_window())
    tokens.extend(_window(DUPLEX_TOKENS.speak, *([100] * 8)))

    plan = plan_history_trim(
        tokens,
        prefix_tokens=0,
        block_size=10,
        required_tokens=45,
        target_tokens=45,
    )

    assert plan is None


def test_thinker2talker_applies_cumulative_trim_to_tokens_rows_and_prompt() -> None:
    prefix_len = 9
    first = [DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    current = [DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    rows = torch.arange(21 * 2, dtype=torch.float32).reshape(21, 2)
    multimodal = {
        "duplex_trimmed_tokens": torch.tensor([13]),
        "duplex_trimmed_windows": torch.tensor([1]),
        "hidden_states": {"layers": {0: rows.clone(), 24: rows.clone()}},
        "embed": {
            "tts_bos": torch.ones((1, 2)),
            "tts_eos": torch.ones((1, 2)),
            "tts_pad": torch.ones((1, 2)),
        },
    }
    output = SimpleNamespace(
        outputs=[SimpleNamespace(cumulative_token_ids=first + current, multimodal_output=multimodal)],
        multimodal_output=multimodal,
        prompt_token_ids=list(range(28)),
    )
    context = SimpleNamespace(
        bridge_states={"duplex": {"runtime_config": {"system_prefix_token_ids": list(range(prefix_len))}}}
    )

    result = thinker2talker([output], _streaming_context=context)[0]

    assert output.prompt_token_ids == list(range(9)) + list(range(19, 28))
    assert output.outputs[0].cumulative_token_ids == first + current
    assert result["model_intermediate_buffer"]["ids"]["prompt"] == list(range(9)) + list(range(19, 28))
    restore_talker_rows(result["model_intermediate_buffer"])
    assert torch.equal(result["model_intermediate_buffer"]["hidden_states"]["output"], rows[:18])


def test_thinker2talker_accepts_owner_compacted_windows_and_prompt() -> None:
    window = [DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    rows = torch.arange(21 * 2, dtype=torch.float32).reshape(21, 2)
    multimodal = {
        "duplex_trimmed_windows": torch.tensor([1]),
        "duplex_history_window_base": torch.tensor([1]),
        "hidden_states": {"layers": {0: rows.clone(), 24: rows.clone()}},
        "embed": {"tts_bos": rows[:1], "tts_eos": rows[:1], "tts_pad": rows[:1]},
    }
    output = SimpleNamespace(
        outputs=[SimpleNamespace(cumulative_token_ids=window, multimodal_output=multimodal)],
        multimodal_output=multimodal,
        prompt_token_ids=list(range(18)),
    )
    context = SimpleNamespace(bridge_states={"duplex": {"runtime_config": {"system_prefix_token_ids": list(range(9))}}})

    result = thinker2talker([output], _streaming_context=context)[0]

    assert result["model_intermediate_buffer"]["ids"]["prompt"] == list(range(18))
    restore_talker_rows(result["model_intermediate_buffer"])
    assert torch.equal(result["model_intermediate_buffer"]["hidden_states"]["output"], rows[:18])


@pytest.mark.parametrize(
    "signal",
    [
        [],
        [DUPLEX_TOKENS.idle],
        [DUPLEX_TOKENS.non_idle],
        [DUPLEX_TOKENS.asr, 900, 901, DUPLEX_TOKENS.asr_eos],
    ],
    ids=["none", "activity_idle", "activity_non_idle", "transcript"],
)
def test_thinker2talker_hands_the_talker_only_tokens_from_speak_on(signal: list[int]) -> None:
    prefix_len = 9
    first = [*signal, DUPLEX_TOKENS.speak, 100, 101, DUPLEX_TOKENS.unit_end]
    second = [*signal, DUPLEX_TOKENS.speak, 102, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    first_rows = prefix_len + AUDIO_WINDOW_PROMPT_TOKENS + len(first) - 1
    total_rows = first_rows + 1 + AUDIO_WINDOW_PROMPT_TOKENS + len(second) - 1
    rows = torch.arange(total_rows * 2, dtype=torch.float32).reshape(total_rows, 2)
    context = SimpleNamespace(
        bridge_states={"duplex": {"runtime_config": {"system_prefix_token_ids": list(range(prefix_len))}}}
    )

    def forward(token_ids: list[int], n_rows: int) -> dict:
        multimodal = {
            "hidden_states": {"layers": {0: rows[:n_rows].clone(), 24: rows[:n_rows].clone()}},
            "embed": {"tts_bos": rows[:1], "tts_eos": rows[:1], "tts_pad": rows[:1]},
        }
        output = SimpleNamespace(
            outputs=[SimpleNamespace(cumulative_token_ids=token_ids, multimodal_output=multimodal)],
            multimodal_output=multimodal,
            prompt_token_ids=list(range(n_rows)),
        )
        return thinker2talker([output], _streaming_context=context)[0]["model_intermediate_buffer"]

    speak_at = len(signal)
    context_rows = prefix_len + AUDIO_WINDOW_PROMPT_TOKENS
    start = forward(first, first_rows)
    assert start["ids"]["all"] == list(range(context_rows)) + first[speak_at:-1]
    restore_talker_rows(start)
    expected = torch.cat([rows[:context_rows], rows[context_rows + speak_at : first_rows]])
    assert torch.equal(start["embed"]["prefill"], expected)

    append = forward(first + second, total_rows)
    second_start = first_rows + 1 + AUDIO_WINDOW_PROMPT_TOKENS
    assert append["ids"]["duplex_talker_append"] == second[speak_at:-1]
    assert append["hidden_states"]["duplex_talker_append"] == rows[second_start + speak_at :].tolist()


def _speak_turn(*, voice: object = "aiden", system_audio_spans: list[list[int]] | None = None) -> tuple[dict, dict]:
    """The first and the second window of one speak turn, as the Talker receives them."""
    prefix_len = 9
    first = [DUPLEX_TOKENS.speak, 100, DUPLEX_TOKENS.unit_end]
    second = [DUPLEX_TOKENS.speak, 101, DUPLEX_TOKENS.turn_eos, DUPLEX_TOKENS.unit_end]
    first_rows = prefix_len + AUDIO_WINDOW_PROMPT_TOKENS + len(first) - 1
    total_rows = first_rows + 1 + AUDIO_WINDOW_PROMPT_TOKENS + len(second) - 1
    rows = torch.arange(total_rows * 2, dtype=torch.float32).reshape(total_rows, 2)
    runtime_config: dict = {"system_prefix_token_ids": list(range(prefix_len))}
    if voice is not None:
        runtime_config["voice"] = voice
    if system_audio_spans is not None:
        runtime_config["system_audio_spans"] = system_audio_spans
    context = SimpleNamespace(bridge_states={"duplex": {"runtime_config": runtime_config}})

    def forward(token_ids: list[int], n_rows: int) -> dict:
        multimodal = {
            "hidden_states": {"layers": {0: rows[:n_rows].clone(), 24: rows[:n_rows].clone()}},
            "embed": {"tts_bos": rows[:1], "tts_eos": rows[:1], "tts_pad": rows[:1]},
        }
        output = SimpleNamespace(
            outputs=[SimpleNamespace(cumulative_token_ids=token_ids, multimodal_output=multimodal)],
            multimodal_output=multimodal,
            prompt_token_ids=list(range(n_rows)),
        )
        return thinker2talker([output], _streaming_context=context)[0]["model_intermediate_buffer"]

    return forward(first, first_rows), forward(first + second, total_rows)


def test_the_turn_start_window_names_the_session_voice_to_the_talker() -> None:
    start, append = _speak_turn(voice="aiden")

    # The Talker spends the voice once, prefilling the turn's first window.
    assert start["speaker"] == "aiden"
    # A later window decodes from the turn's own context and must not resend it.
    assert "speaker" not in append


@pytest.mark.core_model
@pytest.mark.cpu
def test_system_audio_spans_are_sent_only_at_turn_start() -> None:
    spans = [[2, 4], [6, 7]]
    start, append = _speak_turn(system_audio_spans=spans)

    assert start["duplex"]["system_audio_spans"] == spans
    assert start["ids"]["prompt"][:9] == list(range(9))
    assert "system_audio_spans" not in start["duplex"]["runtime_config"]
    assert "system_audio_spans" not in append["duplex"]
    assert "system_audio_spans" not in append["duplex"]["runtime_config"]


def test_a_session_that_asked_for_no_voice_sends_none() -> None:
    start, append = _speak_turn(voice=None)

    assert "speaker" not in start
    assert "speaker" not in append


def test_scheduler_history_trim_can_cut_closed_turns_without_page_alignment() -> None:
    from vllm_omni.model_executor.models.qwen3_omni_duplex.window_kv import (
        Qwen3OmniDuplexSchedulerWindowPolicy,
    )

    prefix = [42] * 9
    tokens = DUPLEX_TOKENS
    # The first closed boundary is at row 13, and subsequent turns are each
    # 64 rows long. No closed boundary is aligned to a 64-row KV page.
    first = _window(tokens.speak, 101, tokens.turn_eos)
    turn = _window(tokens.speak, 102, 103) + _window() * 4 + _window(tokens.turn_eos)
    assert len(first) == 13 and len(turn) == 64
    prompt = prefix + first + turn * 6
    blocks = [SimpleNamespace(block_id=i, ref_cnt=1) for i in (14, 5, 9, 12, 2, 17, 11)]
    other_blocks = [SimpleNamespace(block_id=i, ref_cnt=1) for i in (4, 13)]

    class FullAttentionManager:
        block_size = 64
        req_to_blocks = {"req": blocks, "other": other_blocks}
        num_cached_block = {}

    freed = []
    group = FullAttentionManager()
    scheduler = SimpleNamespace(
        max_model_len=410,
        kv_cache_manager=SimpleNamespace(
            enable_caching=False,
            coordinator=SimpleNamespace(single_type_managers=[group]),
            block_pool=SimpleNamespace(free_blocks=freed.extend),
        ),
    )
    request = SimpleNamespace(
        request_id="req",
        prompt_token_ids=prompt.copy(),
        _all_token_ids=prompt.copy(),
        num_prompt_tokens=len(prompt),
        num_computed_tokens=len(prompt),
        block_hashes=[],
        sampling_params=SimpleNamespace(max_tokens=8),
    )
    update = SimpleNamespace(
        prompt_token_ids=_US,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {"system_prefix_token_ids": prefix},
            },
        },
    )
    policy = Qwen3OmniDuplexSchedulerWindowPolicy()
    policy.prepare_append(scheduler, request, update, segment_output_ids=[], completed_terminator=None)

    assert request.prompt_token_ids == prefix + turn * 5
    assert request._all_token_ids == request.prompt_token_ids
    assert request.num_computed_tokens == request.num_prompt_tokens == len(prefix) + 320
    assert group.req_to_blocks == {"req": [blocks[0], *blocks[2:]], "other": other_blocks}
    trim = update.model_intermediate_buffer["duplex"]["history_trim"]
    assert trim["repack_source_blocks"] == [b.block_id for b in blocks]
    assert trim["repack_target_blocks"] == [b.block_id for b in group.req_to_blocks["req"]]
    assert trim["repack_shift"] == trim["trimmed_tokens"] == 77
    assert trim["repack_rows"] == len(request.prompt_token_ids)
    assert not freed
    policy.observe_progress(request)
    assert freed == [blocks[1]]


def test_scheduler_history_trim_defers_free_until_worker_progress() -> None:
    from vllm_omni.model_executor.models.qwen3_omni_duplex.window_kv import (
        Qwen3OmniDuplexSchedulerWindowPolicy,
    )

    prefix = [42] * 3
    prompt = prefix + sum((_window() for _ in range(16)), [])
    blocks = [SimpleNamespace(block_id=i, ref_cnt=1) for i in range(11)]

    class FullAttentionManager:
        block_size = 16
        req_to_blocks = {"req": blocks}
        num_cached_block = {}

    class BlockPool:
        def __init__(self) -> None:
            self.released = []

        def free_blocks(self, released) -> None:
            self.released.extend(released)

    pool = BlockPool()
    request = SimpleNamespace(
        request_id="req",
        num_in_flight_tokens=0,
        num_output_placeholders=0,
        num_computed_tokens=len(prompt),
        num_prompt_tokens=len(prompt),
        prompt_token_ids=prompt.copy(),
        _all_token_ids=prompt.copy(),
        block_hashes=[],
        mm_features=[],
        sampling_params=SimpleNamespace(max_tokens=8),
    )
    update = SimpleNamespace(
        prompt_token_ids=[DUPLEX_TOKENS.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {"system_prefix_token_ids": prefix},
            }
        },
    )
    scheduler = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(async_scheduling=False),
            model_config=SimpleNamespace(max_model_len=100),
        ),
        max_model_len=100,
        kv_cache_manager=SimpleNamespace(
            enable_caching=False,
            coordinator=SimpleNamespace(single_type_managers=[FullAttentionManager()]),
            block_pool=pool,
        ),
    )
    policy = Qwen3OmniDuplexSchedulerWindowPolicy()

    assert policy.prepare_append(
        scheduler,
        request,
        update,
        segment_output_ids=[],
        completed_terminator=None,
    ) is None
    assert request._duplex_trimmed_windows > 0
    assert update.model_intermediate_buffer["duplex"]["history_trim"]["source_block_id"] >= 0
    assert pool.released == []

    policy.observe_progress(request)
    assert pool.released


@pytest.mark.parametrize("repack", [False, True], ids=["aligned", "unaligned"])
def test_worker_history_trim_uses_mrv2_rope_state_and_kv_layout(repack: bool) -> None:
    from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
        Qwen3OmniDuplexForConditionalGeneration,
    )

    prefix_tokens, block_size, prompt_len = 9, 16, 26
    cache = torch.arange(5 * 2 * block_size * 3).reshape(5, 2, block_size, 3).clone()
    original = cache.clone()
    positions = torch.arange(prompt_len).repeat(3, 1)

    class RopeState:
        def read_prefill_positions(self, req_index: int, length: int) -> torch.Tensor:
            assert req_index == 4 and length == prompt_len
            return positions

        @staticmethod
        def get_prefill_delta(req_index: int) -> int:
            assert req_index == 4
            return 0

        def update_prefill_positions(self, req_index: int, updated: torch.Tensor, delta: int) -> None:
            assert req_index == 4
            positions.copy_(updated)
            self.staged_delta = delta

        def apply_staged_writes(self) -> None:
            self.delta = self.staged_delta

    cumulative = 371 if repack else 352
    trim = {
        "source_block_id": 1 if repack else 2,
        "prefix_tokens": prefix_tokens,
        "block_size": block_size,
        "trimmed_tokens": cumulative,
    }
    if repack:
        trim.update(repack_source_blocks=[0, 1, 2], repack_target_blocks=[0, 2], repack_shift=19, repack_rows=26)
    else:
        trim["prefix_block_id"] = 0
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"req": 4}),
        model_state=SimpleNamespace(rope_state=RopeState()),
        kv_caches=[cache],
    )
    scheduled = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req",
                prefill_token_ids=list(range(prompt_len)),
                model_intermediate_buffer={"duplex": {"history_trim": trim}},
            )
        ]
    )

    Qwen3OmniDuplexForConditionalGeneration.apply_duplex_kv_reanchor(
        SimpleNamespace(model_stage="thinker"), runner, scheduled
    )

    assert torch.equal(cache[0, :, :prefix_tokens, :], original[0, :, :prefix_tokens, :])
    if repack:
        for row in range(prefix_tokens, prompt_len):
            target_page, target_offset = divmod(row, block_size)
            source_page, source_offset = divmod(row + 19, block_size)
            assert torch.equal(cache[2 * target_page, :, target_offset, :], original[source_page, :, source_offset, :])
        assert torch.equal(cache[2, :, prompt_len - block_size :, :], original[2, :, prompt_len - block_size :, :])
    else:
        assert torch.equal(cache[0, :, prefix_tokens:, :], original[2, :, prefix_tokens:, :])
    assert torch.equal(cache[3:], original[3:])
    assert positions[:, :prefix_tokens].tolist() == [list(range(prefix_tokens))] * 3
    assert positions[:, prefix_tokens:].tolist() == [list(range(prefix_tokens + cumulative, prompt_len + cumulative))] * 3
    assert runner.model_state.rope_state.delta == cumulative
    assert not {"source_block_id", "repack_shift", "prefix_block_id"}.intersection(trim)


def test_audio_window_rejects_missing_audio() -> None:
    with pytest.raises(ValueError, match="audio payload"):
        build_audio_window_prompt(
            request_id="request",
            fence=DuplexFence(session_id="session", epoch=0, turn_id=1),
            session_config={},
            runtime_config={},
            seq=1,
            turn_seq=1,
            payload={},
            final=False,
        )
