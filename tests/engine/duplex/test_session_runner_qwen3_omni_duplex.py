# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import struct
from types import SimpleNamespace

import pybase64 as base64
import pytest
import torch

from tests.engine.duplex.test_session_runner import Harness, append_audio, close_harness, find, open_harness, types
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import DuplexStageSubmission, DuplexStageSubmissionResult
from vllm_omni.engine.duplex.session.helpers import assistant_playback_active
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import INPUT_SAMPLES_PER_UNIT
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_WINDOW = INPUT_SAMPLES_PER_UNIT
_TAIL = _WINDOW // 4


def _pcm(value: float, samples: int) -> bytes:
    return struct.pack("<f", value) * samples


def _submitted_pcm(submission: DuplexStageSubmission) -> bytes:
    payload = submission.prompt["model_intermediate_buffer"]["duplex"]["payload"]
    return base64.b64decode(payload["audio"])


def _stage2_audio(request_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id, finished=False, outputs=[], multimodal_output={"audio": [torch.zeros(2400)]}
    )


async def _open_with_reply(monkeypatch: pytest.MonkeyPatch, *, completed: bool = False) -> tuple[Harness, str, str]:
    plugin = Qwen3OmniDuplexPlugin(lambda *_: "cGNt")
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda *_: [10])
    h = await open_harness(plugin=plugin, stage_count=3, modalities=("audio", "text"), model="qwen3-omni-duplex")
    try:
        plugin.data_plane.set_audio_stage(2)
        h.session.config.playback_commit_policy = "ack_only"
        await h.run(append_audio(samples=_WINDOW, value=0))
        request_id = h.stage0_request_id()
        tokens = [DUPLEX_TOKENS.speak, 101]
        if completed:
            tokens.append(DUPLEX_TOKENS.turn_eos)
        tokens.append(DUPLEX_TOKENS.unit_end)
        output = SimpleNamespace(
            request_id=request_id,
            finished=False,
            outputs=[SimpleNamespace(text="reply", token_ids=tokens[-1:], cumulative_token_ids=tokens)],
        )
        h.deliver(output, stage_id=0, segment_finished=True, segment_token_ids=tokens)
        events = await h.deliver_and_settle(_stage2_audio(request_id), stage_id=2)
        response_id = find(events, "response.output_audio.delta").to_realtime()["response_id"]
        assert h.session.active_response_id == (None if completed else response_id)
        assert assistant_playback_active(h.session)
        assert h.session.pending_input_bytes == 0
    except BaseException:
        await close_harness(h)
        raise
    return h, request_id, response_id


@pytest.mark.asyncio
async def test_barge_in_preserves_reserved_windows_in_wire_order(monkeypatch: pytest.MonkeyPatch) -> None:
    h, old_request, old_reply = await _open_with_reply(monkeypatch)
    try:
        submit = h.port.submit
        submitted = asyncio.Event()

        async def pause_after_submission(submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
            result = await submit(submission)
            if not submitted.is_set():
                submitted.set()
                await asyncio.Future()  # Cancel after the port records A, before the runner confirms it.
            return result

        monkeypatch.setattr(h.port, "submit", pause_after_submission)
        h.submit(append_audio(samples=_WINDOW, value=0.25))
        await asyncio.wait_for(submitted.wait(), timeout=3)
        h.submit(append_audio(samples=_WINDOW, value=0.5))
        h.submit(append_audio(samples=_TAIL, value=0.75))
        events = await h.run(commands.BargeIn())

        done = find(events, "response.done").to_realtime()
        assert done["response_id"] == old_reply and done["response"]["status"] == "cancelled"
        assert h.session.epoch == 1
        assert h.port.aborts == [[old_request]]
        assert len(h.port.submissions) == 2  # Opening window plus A; B was waiting behind A.
        assert _submitted_pcm(h.port.submissions[-1]) == _pcm(0.25, _WINDOW)
        buffer = h.runner.model_state.audio_buffer
        assert not buffer.has_reserved()
        assert h.session.pending_input_bytes == buffer.pending_byte_count == (2 * _WINDOW + _TAIL) * 4
        late = await h.deliver_and_settle(_stage2_audio(old_request), stage_id=2, epoch=0)
        assert "response.output_audio.delta" not in types(late)

        await h.run(append_audio(samples=_WINDOW - _TAIL, value=-0.25))
        # One window per append; use two distinct extra samples to drain the remaining windows.
        for _ in range(2):
            await h.run(append_audio(samples=1, value=-0.5))
        new = h.port.submissions[2:]
        assert all(submission.context.request_id == h.stage0_request_id(epoch=1) for submission in new)
        assert list(map(_submitted_pcm, new)) == [
            _pcm(0.25, _WINDOW),
            _pcm(0.5, _WINDOW),
            _pcm(0.75, _TAIL) + _pcm(-0.25, _WINDOW - _TAIL),
        ]
        assert h.session.pending_input_bytes == buffer.pending_byte_count == 8
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_barge_in_preserves_tail_without_replaying_confirmed_pcm(monkeypatch: pytest.MonkeyPatch) -> None:
    h, old_request, _ = await _open_with_reply(monkeypatch)
    try:
        await h.run(append_audio(samples=_WINDOW, value=0.25))
        assert h.port.submissions[1].context.request_id == old_request
        assert _submitted_pcm(h.port.submissions[1]) == _pcm(0.25, _WINDOW)
        assert h.session.pending_input_bytes == 0
        await h.run(append_audio(samples=_TAIL, value=0.75))
        await h.run(commands.BargeIn())
        await h.run(append_audio(samples=_WINDOW - _TAIL, value=-0.25))
        [submission] = h.port.submissions[2:]
        assert submission.context.request_id == h.stage0_request_id(epoch=1)
        assert _submitted_pcm(submission) == _pcm(0.75, _TAIL) + _pcm(-0.25, _WINDOW - _TAIL)
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_barge_in_during_playback_keeps_partial_pcm(monkeypatch: pytest.MonkeyPatch) -> None:
    h, _, old_reply = await _open_with_reply(monkeypatch, completed=True)
    try:
        await h.run(append_audio(samples=_TAIL, value=0.75))
        assert h.session.active_response_id is None and assistant_playback_active(h.session)
        events = await h.run(commands.BargeIn())
        assert find(events, "output_audio_buffer.cleared").to_realtime()["response_id"] == old_reply
        assert "response.done" not in types(events)
        assert h.session.epoch == 1
        assert h.session.pending_input_bytes == _TAIL * 4

        await h.run(append_audio(samples=_WINDOW - _TAIL, value=-0.25))
        [submission] = h.port.submissions[1:]
        assert submission.context.request_id == h.stage0_request_id(epoch=1)
        assert _submitted_pcm(submission) == _pcm(0.75, _TAIL) + _pcm(-0.25, _WINDOW - _TAIL)
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [commands.CancelInput, commands.ClearInput])
async def test_explicit_input_clear_drops_partial_pcm(
    monkeypatch: pytest.MonkeyPatch, command: type[commands.DuplexCommand]
) -> None:
    h, _, _ = await _open_with_reply(monkeypatch, completed=True)
    try:
        await h.run(append_audio(samples=_TAIL, value=0.75))
        events = await h.run(command())
        assert types(events).count("input_audio_buffer.cleared") == 1
        assert h.session.pending_input_bytes == 0
        await h.run(append_audio(samples=_WINDOW - _TAIL, value=-0.25))
        assert len(h.port.submissions) == 1
    finally:
        await close_harness(h)
