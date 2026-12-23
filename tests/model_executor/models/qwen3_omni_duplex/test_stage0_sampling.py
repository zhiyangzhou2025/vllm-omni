# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 sampling stays inside one Thinker window."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.sampling import (
    Stage0Windows,
    ThinkerProtocolError,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
    Qwen3OmniDuplexForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS


class _Stage(Qwen3OmniDuplexForConditionalGeneration):
    def __init__(self) -> None:
        self.model_stage = "thinker"
        self._stage0_windows = Stage0Windows("none")



def _row(request_id: str, row_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(row_idx=row_idx, request_id=request_id)


def _sample(stage, logits, *request_ids):
    tokens = logits.argmax(dim=-1, keepdim=True)
    stage._advance_windows(tokens, request_ids)
    return SimpleNamespace(sampled_token_ids=tokens)


def test_control_step_can_only_sample_listen_or_speak() -> None:
    stage = _Stage()
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    logits[0, DUPLEX_TOKENS.listen] = 1.0
    logits[0, DUPLEX_TOKENS.speak] = 2.0

    stage.prepare_duplex_sampling(logits, None, (_row("req"),))
    sampled = _sample(stage, logits, "req")

    assert int(sampled.sampled_token_ids[0, 0]) == DUPLEX_TOKENS.speak
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.listen - 1])


@pytest.mark.core_model
@pytest.mark.cpu
def test_control_logit_bias_reaches_sampler_and_expires_with_window() -> None:
    stage = _Stage()
    row = _row("req")
    row.payload = {"control_logit_bias": {"listen": -1.0, "launch": 3.0, "cancel": -4.0}}

    def logits_for(row: SimpleNamespace) -> torch.Tensor:
        logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
        stage.prepare_duplex_sampling(logits, None, (row,))
        return logits

    logits = logits_for(row)
    assert logits[0, DUPLEX_TOKENS.speak] == 5.0
    assert logits[0, DUPLEX_TOKENS.listen] == 4.0
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.launch])
    assert _sample(stage, logits, "req").sampled_token_ids.item() == DUPLEX_TOKENS.speak
    row.payload = {"control_logit_bias": {}}
    logits = logits_for(row)
    assert logits[0, DUPLEX_TOKENS.launch] == 8.0
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.cancel])
    assert logits[0, 100] == 5.0
    assert logits_for(_row("other"))[0, DUPLEX_TOKENS.speak] == 5.0
    window = stage._stage0_windows.window_for("req")
    window.observe(DUPLEX_TOKENS.launch)
    window.observe(DUPLEX_TOKENS.unit_end)
    assert logits_for(row)[0, DUPLEX_TOKENS.speak] == 5.0
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.speak)
    logits = logits_for(row)
    assert logits[0, DUPLEX_TOKENS.cancel] == 5.0
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.launch])
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.unit_end)
    row.payload = {"control_logit_bias": {"cancel": -4.0}}
    logits_for(row)
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.speak)
    assert logits_for(row)[0, DUPLEX_TOKENS.cancel] == 1.0


@pytest.mark.core_model
@pytest.mark.cpu
def test_positive_listen_control_logit_bias_prefers_listen() -> None:
    stage = _Stage()
    row = _row("req")
    row.payload = {"control_logit_bias": {"listen": 2.0}}
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)

    stage.prepare_duplex_sampling(logits, None, (row,))

    assert logits[0, DUPLEX_TOKENS.listen] == 7.0
    assert logits[0, DUPLEX_TOKENS.speak] == 5.0
    assert _sample(stage, logits, "req").sampled_token_ids.item() == DUPLEX_TOKENS.listen


def test_listen_forces_unit_end_before_the_window_closes() -> None:
    stage = _Stage()
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), float("-inf"))
    logits[0, DUPLEX_TOKENS.listen] = 3.0
    stage.prepare_duplex_sampling(logits, None, (_row("req"),))

    stage._advance_windows(torch.tensor([[DUPLEX_TOKENS.listen]]), ["req"])
    assert stage._stage0_windows.window_for("req").state.phase == "post_listen"

    # The constraint leaves exactly one legal token on the next step, and that
    # token is the request's stop token.
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    stage.prepare_duplex_sampling(logits, None, (_row("req"),))
    assert int(torch.isfinite(logits[0]).sum()) == 1
    sampled = _sample(stage, logits, "req")

    assert int(sampled.sampled_token_ids[0, 0]) == DUPLEX_TOKENS.unit_end
    # The closed window is dropped, so the next step starts a fresh window.
    assert stage._stage0_windows.window_for("req").state.phase == "control"


def test_a_phase_whose_only_token_was_already_masked_fails_loudly() -> None:
    stage = _Stage()
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.listen)

    # ``<|unit_end|>`` is the request's stop token, so an upstream processor can
    # mask it. Leaving the row all ``-inf`` would make the sampler draw an
    # arbitrary token that the window then rejects with no trace.
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    logits[0, DUPLEX_TOKENS.unit_end] = float("-inf")

    with pytest.raises(ThinkerProtocolError):
        stage.prepare_duplex_sampling(logits, None, (_row("req"),))


def test_text_phases_keep_text_and_drop_only_the_illegal_protocol_tokens() -> None:
    stage = _Stage()
    window = stage._stage0_windows.window_for("req")
    window.observe(DUPLEX_TOKENS.speak)

    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    stage.prepare_duplex_sampling(logits, None, (_row("req"),))

    # ``<|speak|>`` opens the text phase, so ordinary tokens stay drawable and
    # only the protocol tokens the phase forbids are masked.
    assert torch.isfinite(logits[0, 100])
    assert torch.isfinite(logits[0, DUPLEX_TOKENS.unit_end])
    assert torch.isfinite(logits[0, DUPLEX_TOKENS.turn_eos])
    assert torch.isfinite(logits[0, DUPLEX_TOKENS.launch])
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.chunk_eos])
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.listen])
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.cancel])


def _close_speak_window(stage: _Stage, *actions: int) -> None:
    window = stage._stage0_windows.window_for("req")
    for token_id in (DUPLEX_TOKENS.speak, *actions, DUPLEX_TOKENS.unit_end):
        window.observe(token_id)
    assert window.closed


def _speak_logits(stage: _Stage) -> torch.Tensor:
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.speak)
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    stage.prepare_duplex_sampling(logits, None, (_row("req"),))
    return logits


def test_system2_generation_outlives_its_window_until_cancel() -> None:
    stage = _Stage()
    _close_speak_window(stage, DUPLEX_TOKENS.launch)
    # Two windows later the launched generation still runs: only cancel is legal.
    _close_speak_window(stage)
    logits = _speak_logits(stage)
    assert torch.isfinite(logits[0, DUPLEX_TOKENS.cancel])
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.launch])
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.cancel)
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.unit_end)

    logits = _speak_logits(stage)
    assert torch.isfinite(logits[0, DUPLEX_TOKENS.launch])
    assert torch.isneginf(logits[0, DUPLEX_TOKENS.cancel])
    # Another request never sees this request's generation.
    assert not stage._stage0_windows.window_for("other").state.active_generation


def test_cancel_then_launch_keeps_a_generation_running() -> None:
    stage = _Stage()
    _close_speak_window(stage, DUPLEX_TOKENS.launch)
    _close_speak_window(stage, DUPLEX_TOKENS.cancel, DUPLEX_TOKENS.launch)

    assert stage._stage0_windows.window_for("req").state.active_generation


@pytest.mark.parametrize(("result", "active"), [("partial", True), ("final", False)])
def test_only_a_final_tool_result_ends_the_generation(result: str, active: bool) -> None:
    stage = _Stage()
    _close_speak_window(stage, DUPLEX_TOKENS.launch)
    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    row = SimpleNamespace(
        row_idx=0, request_id="req", payload={"system2_result": result, "system2_launch_window": 1}
    )
    stage.prepare_duplex_sampling(logits, None, (row,))
    # The result applies when a window opens; later steps of it do not reset it.
    assert stage._stage0_windows.window_for("req").state.active_generation is active
    stage._stage0_windows.window_for("req").observe(DUPLEX_TOKENS.listen)
    stage.prepare_duplex_sampling(torch.full_like(logits, 5.0), None, (_row("req"),))
    assert stage._stage0_windows.window_for("req").state.active_generation is active


def test_turn_eos_forces_unit_end_before_the_window_closes() -> None:
    stage = _Stage()
    window = stage._stage0_windows.window_for("req")
    window.observe(DUPLEX_TOKENS.speak)
    window.observe(100)

    # The turn
    # ends here, but the window stays open until the forced unit_end.
    stage._advance_windows(torch.tensor([[DUPLEX_TOKENS.turn_eos]]), ["req"])
    assert stage._stage0_windows.window_for("req").state.phase == "post_turn_eos"

    logits = torch.full((1, DUPLEX_TOKENS.non_idle + 1), 5.0)
    stage.prepare_duplex_sampling(logits, None, (_row("req"),))
    assert int(torch.isfinite(logits[0]).sum()) == 1
    sampled = _sample(stage, logits, "req")

    assert int(sampled.sampled_token_ids[0, 0]) == DUPLEX_TOKENS.unit_end
    assert stage._stage0_windows.window_for("req").state.phase == "control"


def test_mrv2_sampler_only_advances_kept_duplex_rows() -> None:
    from vllm_omni.model_executor.models.qwen3_omni_duplex.mrv2_sampler import Qwen3OmniDuplexThinkerSampler

    stage = _Stage()
    stage._duplex_sampling_payloads = {"partial": {}, "audio": {}}
    sampler = Qwen3OmniDuplexThinkerSampler(
        lambda logits, _batch: SimpleNamespace(sampled_token_ids=logits.argmax(dim=-1, keepdim=True)), stage
    )
    batch = SimpleNamespace(
        req_ids=["partial", "plain", "audio"],
        num_draft_tokens=0,
        is_prefilling_np=[True, False, True],
        num_computed_prefill_tokens_np=[0, 0, 2],
        num_scheduled_tokens=[1, 1, 1],
        prefill_len_np=[3, 0, 3],
    )
    logits = torch.zeros(3, DUPLEX_TOKENS.non_idle + 1)
    logits[:, 23] = 10
    logits[2, DUPLEX_TOKENS.listen] = 5
    assert sampler(logits, batch).sampled_token_ids.flatten().tolist() == [23, 23, DUPLEX_TOKENS.listen]
    assert "partial" not in stage._stage0_windows._windows

    batch.req_ids = ["audio", "plain", "partial"]
    batch.is_prefilling_np = [False, False, True]
    batch.num_computed_prefill_tokens_np = [3, 0, 0]
    logits = torch.zeros_like(logits)
    logits[:, 23] = 10
    assert sampler(logits, batch).sampled_token_ids.flatten().tolist() == [DUPLEX_TOKENS.unit_end, 23, 23]
    stage._finish_duplex_requests({"audio"})
    assert "audio" not in stage._stage0_windows._windows
    assert "audio" not in stage._duplex_sampling_payloads
    assert "partial" in stage._duplex_sampling_payloads
