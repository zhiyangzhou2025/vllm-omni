# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import Request

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.talker_row import audio_row_mask
from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
    Qwen3OmniDuplexForConditionalGeneration,
)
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
    assert buffer["hidden_states"]["output"] == rows[context_rows].tolist()
    assert buffer["embed"]["prefill"] == rows[[*context_rows, 38, 39, 40]].tolist()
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
    assert result["model_intermediate_buffer"]["hidden_states"]["output"] == rows[:18].tolist()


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
    assert result["model_intermediate_buffer"]["hidden_states"]["output"] == rows[:18].tolist()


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
    assert start["embed"]["prefill"] == rows[:context_rows].tolist() + rows[context_rows + speak_at : first_rows].tolist()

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


@pytest.mark.parametrize("remaining_capacity", [1, AUDIO_WINDOW_PROMPT_TOKENS + 31])
@pytest.mark.parametrize("enforce_eager,async_scheduling", [(True, False), (False, False), (False, True)])
def test_history_trim_detaches_only_its_own_kv_pages_until_worker_ack(
    remaining_capacity: int, enforce_eager: bool, async_scheduling: bool
) -> None:
    prefix = [42] * 9
    prompt = prefix + sum((_window() for _ in range(120)), [])
    config = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
            )
        ],
    )
    manager = KVCacheManager(
        config, max_model_len=2048, scheduler_block_size=16, hash_block_size=16, enable_caching=False
    )
    requests = [Request(f"duplex-trim-{i}", prompt.copy(), SamplingParams(max_tokens=32), None) for i in range(2)]
    for request in requests:
        assert manager.allocate_slots(request, num_new_tokens=len(prompt)) is not None
        request.num_computed_tokens = len(prompt)
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.kv_cache_manager = manager
    scheduler._duplex_history_trim_pending = {}
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Qwen3OmniDuplexForConditionalGeneration"],
            max_model_len=len(prompt) + remaining_capacity,
            enforce_eager=enforce_eager,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
    )
    other_before = manager.get_block_ids(requests[1].request_id)[0]
    update = SimpleNamespace(
        prompt_token_ids=[DUPLEX_TOKENS.unit_start] * 9,
        model_intermediate_buffer={
            "duplex": {"data_plane": True, "runtime_config": {"system_prefix_token_ids": prefix}}
        },
    )

    trim = scheduler._trim_qwen3_omni_duplex_history(requests[0], update)

    if async_scheduling:
        assert trim is None
        assert requests[0].prompt_token_ids == prompt
        assert manager.get_block_ids(requests[1].request_id)[0] == other_before
        for request in requests:
            manager.free(request)
        return

    assert trim is not None
    held = trim["held_blocks"]
    assert held and all(block.ref_cnt == 1 for block in held)
    assert manager.get_block_ids(requests[1].request_id)[0] == other_before
    assert set(manager.get_block_ids(requests[0].request_id)[0]).isdisjoint(block.block_id for block in held)
    assert requests[0]._duplex_trimmed_windows > 0
    assert requests[0]._duplex_trimmed_tokens % 16 == 0
    assert (
        requests[0].num_computed_tokens + len(update.prompt_token_ids) + requests[0].sampling_params.max_tokens
        <= scheduler.vllm_config.model_config.max_model_len
    )
    scheduler._duplex_history_trim_pending[requests[0].request_id] = (held, requests[0].num_computed_tokens, 0)
    req_id = requests[0].request_id
    computed = requests[0].num_computed_tokens
    scheduled = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=req_id, num_computed_tokens=computed - 1)],
        num_scheduled_tokens={req_id: 1},
    )
    scheduler._ack_duplex_history_trims(scheduled)
    assert req_id in scheduler._duplex_history_trim_pending
    assert all(block.ref_cnt == 1 for block in held)
    scheduled.scheduled_new_reqs[0].num_computed_tokens = computed
    scheduler._ack_duplex_history_trims(scheduled)
    assert req_id not in scheduler._duplex_history_trim_pending
    assert all(block.ref_cnt == 0 for block in held)
    assert manager.get_block_ids(requests[1].request_id)[0] == other_before
    for request in requests:
        manager.free(request)


def test_worker_history_trim_copies_prefix_page_tail_and_restores_absolute_positions() -> None:
    prefix_tokens = 9
    cache = torch.arange(5 * 2 * 16 * 3).reshape(5, 2, 16, 3).clone()
    original_prefix = cache[0, :, :prefix_tokens, :].clone()
    original_tail = cache[2, :, prefix_tokens:, :].clone()
    req_state = SimpleNamespace(
        num_prompt_tokens=26,
        mrope_positions=torch.arange(26).repeat(3, 1),
        mrope_position_delta=0,
    )
    trim = {
        "source_block_id": 2,
        "prefix_block_id": 0,
        "prefix_tokens": prefix_tokens,
        "block_size": 16,
        "trimmed_tokens": 352,
    }
    runner = SimpleNamespace(requests={"req": req_state}, kv_caches=[cache])
    scheduled = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req", model_intermediate_buffer={"duplex": {"history_trim": trim}})]
    )

    Qwen3OmniDuplexForConditionalGeneration.apply_duplex_kv_reanchor(
        SimpleNamespace(model_stage="thinker"), runner, scheduled
    )

    assert torch.equal(cache[0, :, :prefix_tokens, :], original_prefix)
    assert torch.equal(cache[0, :, prefix_tokens:, :], original_tail)
    assert req_state.mrope_positions[:, :prefix_tokens].tolist() == [list(range(prefix_tokens))] * 3
    assert req_state.mrope_positions[:, prefix_tokens:].tolist() == [list(range(prefix_tokens + 352, 26 + 352))] * 3
    assert req_state.mrope_position_delta == 352
    assert "source_block_id" not in trim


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
