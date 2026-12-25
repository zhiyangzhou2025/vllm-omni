# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import pytest_asyncio

from tests.engine.test_duplex_orchestrator import SESSION_ID, _build, _close, _open
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio
from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.audio_input import SophonAudioInput
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.pcm_controller import SophonPcmController
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.stage0 import SophonStage0

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _pcm(voiced=15, silent=10):
    return np.repeat(np.array([0.125] * voiced + [0.0] * silent, dtype="<f4"), 320)


def _append(pcm, fmt="pcm_f32le", rate=16000):
    return commands.AppendAudio(audio=pcm.tobytes(), format=fmt, sample_rate_hz=rate)


class _Prompts:
    def turn_check(self, question, audio):
        self.question = question
        self.audio = audio
        return {"prompt_token_ids": [1]}

    def thinker(self, user, history, **kwargs):
        self.thought_audio = user.audio
        return {"prompt_token_ids": [2]}

    def speaker(self, user, history, **kwargs):
        self.speaker_audio = user.audio
        return {"prompt_token_ids": [3]}


class _Session:
    def __init__(self, orch, session_id):
        self.orch = orch
        self.session_id = session_id
        self.buffer = DuplexOutputBuffer(max_bytes=65536, max_events=64)
        self.prompts = _Prompts()
        self.requests = asyncio.Queue()

    def private_request_ids(self):
        # The manager also reserves the conventional Stage 0 slot at open.
        return {rid for rid in self.runner.session.resource_request_ids() if ".r.private-" in rid}

    async def send(self, command):
        # 私有任务可以一直等待模型；只等公开事件或阶段提交，不等待所有后台任务。
        from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage

        message = DuplexSessionCommandMessage(session_id=self.session_id, command=command)
        assert await self.orch._dispatch_message(message)

    async def next_event(self, expected):
        event = await asyncio.wait_for(self.buffer.get(), 2)
        assert event.type == expected, event
        return event

    async def until(self, expected):
        events = []
        async with asyncio.timeout(2):
            while True:
                event = await self.buffer.get()
                assert event.type != "error", event
                events.append(event)
                if event.type == expected:
                    return events

    async def start(self, pcm=None):
        await self.send(_append(_pcm() if pcm is None else pcm))
        self.onset = await self.next_event("input_audio_buffer.speech_started")
        states = dict([await asyncio.wait_for(self.requests.get(), 2) for _ in range(3)])
        assert set(states) == {1, 60, 1600}
        return states

    async def complete(self, state, text, *, stop=True):
        lp = SimpleNamespace(decoded_token=text, logprob=0.0)
        completion = SimpleNamespace(
            text=text, finish_reason="stop" if stop else "length", token_ids=[1], logprobs=[{1: lp}]
        )
        output = SimpleNamespace(request_id=state.request_id, outputs=[completion], finished=True)
        await self.orch._route_output(0, 0, output, state, None)

    async def release(self, states, *, stop=True):
        await self.complete(states[1600], "<think>private</think>")
        await self.complete(states[60], "Hello!", stop=stop)
        await self.complete(states[1], self.prompts.question.finished_letter)
        end = await self.next_event("input_audio_buffer.speech_stopped")
        committed = (await self.until("input_audio_buffer.committed"))[-1]
        assert self.onset.item_id == end.item_id == committed.item_id
        assert end.audio_end_ms == 500


@pytest_asyncio.fixture
async def opened(mocker, request):
    config = DuplexSessionRuntimeConfig(
        max_sessions=2,
        max_pending_turns_per_session=1,
        max_pending_input_bytes_per_session=getattr(request, "param", 256000),
    )
    plugin = AuraDuplexPlugin(encode_audio)
    capabilities = plugin.capabilities(max_sessions=2)
    mocker.patch.object(
        plugin,
        "capabilities",
        return_value=replace(
            capabilities,
            required_input_modalities=frozenset({"audio"}),
            optional_input_modalities=frozenset(),
            supports_client_commit=False,
            supports_model_native_turn_policy=True,
        ),
    )
    orch, clients, rpc, output = _build(stages=3, runtime_config=config, plugin=plugin)
    sessions = {}
    submit = orch.submit

    async def capture(submission):
        result = await submit(submission)
        ctx = submission.context
        assert ctx.private_output and ctx.stage_id == ctx.final_stage_id == 0
        sessions[ctx.session_id].requests.put_nowait(
            (ctx.sampling_params[0].max_tokens, orch.request_states[ctx.request_id])
        )
        return result

    def controller(runner):
        s = sessions[runner.session.session_id]
        s.runner = runner
        s.detect = mocker.spy(runner.control, "run_turn_detection")
        s.controller = SophonPcmController(
            runner,
            SophonStage0(runner.private_stages, s.prompts),
            lambda: pytest.fail("text-only"),
            encode_audio=encode_audio,
            identity="Sophon",
            language="en",
            timeout_s=15,
            check_timeout_s=15,
            audio_input=SophonAudioInput(max_turn_frames=60),
        )
        return s.controller

    mocker.patch.object(orch, "submit", side_effect=capture)
    mocker.patch.object(orch.plugin, "create_pcm_controller", side_effect=controller)

    async def open_session(session_id=SESSION_ID):
        s = sessions[session_id] = _Session(orch, session_id)
        s.rpc = rpc
        s.output = output
        s.clients = clients
        assert (await _open(orch, rpc, session_id=session_id, output_buffer=s.buffer)).ok
        await s.next_event("session.created")
        await s.next_event("session.updated")
        return s

    try:
        yield open_session
    finally:
        await orch.session_manager.shutdown()


async def test_mailbox_pcm_release_and_private_outputs(opened):
    s = await opened()
    pcm = _pcm()
    await s.send(_append((pcm[:773] * 32768).astype("<i2"), "pcm16"))
    states = await s.start(pcm[773:])
    np.testing.assert_array_equal(s.prompts.audio, pcm)
    for audio in (s.prompts.thought_audio, s.prompts.speaker_audio):
        np.testing.assert_array_equal(audio, pcm[: 18 * 320])
    assert s.runner.session.active_response_id is None
    await s.release(states)
    events = await s.until("response.done")
    assert [e.delta for e in events if e.type == "response.output_text.delta"] == ["Hello!"]
    assert sum(e.type == "response.created" for e in events) == 1
    assert not s.private_request_ids() and s.runner.session.pending_input_bytes == 0
    assert all(not c.add_request_calls for c in s.clients[1:])
    s.detect.assert_not_called()


@pytest.mark.parametrize("opened", [4000], indirect=True)
async def test_pcm_admission_and_recovery(opened):
    s = await opened()
    for command, code in [
        (_append(_pcm(4, 0)), "input_backpressure"),
        (_append(np.ones(1500, dtype="<i2"), "pcm16"), "input_backpressure"),
        (_append(_pcm(3, 0), rate=24000), "bad_audio"),
        (_append(_pcm(3, 0), fmt="invalid"), "bad_audio"),
        (_append(np.full(960, np.nan, dtype="<f4")), "bad_audio"),
        (commands.Commit(), "bad_event"),
        (commands.Commit(), "bad_event"),
        (commands.CreateResponse(), "bad_event"),
        (commands.UpdateSession(patch={"turn_detection": {"type": "server_vad"}}), "unsupported_turn_detection"),
    ]:
        await s.send(command)
        assert (await s.next_event("error")).code == code
        assert s.runner.session.pending_input_bytes == s.runner.session.pending_input_turns == 0
    await s.send(_append(_pcm(3, 0)))
    assert (await s.next_event("input_audio_buffer.speech_started")).audio_start_ms == 0
    s.detect.assert_not_called()


async def test_clear_discards_speculation_for_one_session_only(opened):
    a, b = await opened(), await opened("other")
    await a.start()
    states = await b.start()
    await a.send(commands.ClearInput())
    await a.next_event("input_audio_buffer.cleared")
    await b.release(states)
    await b.until("response.done")
    async with asyncio.timeout(2):
        while a.private_request_ids():
            await asyncio.sleep(0)
    assert a.runner.session.active_response_id is None and a.runner.session.input_commit_seq == 0
    assert b.runner.session.input_commit_seq == 1
    await a.send(_append(_pcm(0, 50)))
    await a.send(commands.ClearInput())
    await a.next_event("input_audio_buffer.cleared")
    assert a.requests.empty()


@pytest.mark.parametrize("cancel", [commands.CancelResponse(), commands.CancelInput(), commands.BargeIn()])
async def test_cancel_live_reply_once_after_target_check(opened, cancel):
    s = await opened()
    await s.release(await s.start(), stop=False)
    await s.until("response.output_text.delta")
    _, pending = await asyncio.wait_for(s.requests.get(), 2)
    rid = s.runner.session.active_response_id
    assert rid is not None
    await s.send(commands.ClearInput())
    await s.next_event("input_audio_buffer.cleared")
    await s.send(commands.CancelResponse(response_id="wrong"))
    assert (await s.next_event("error")).code == "response_not_active"
    assert s.runner.session.active_response_id == rid and pending.request_id in s.orch.request_states
    await s.send(cancel)
    events = await s.until("response.done")
    assert events[-1].response_id == rid
    assert events[-1].status == "cancelled"
    await s.next_event("rate_limits.updated")
    await s.send(commands.Commit())
    if isinstance(cancel, commands.CancelInput):
        await s.next_event("input_audio_buffer.cleared")
    assert (await s.next_event("error")).code == "bad_event"
    async with asyncio.timeout(2):
        while s.controller._replies._tasks:
            await asyncio.sleep(0)
    assert not s.private_request_ids() and pending.request_id not in s.orch.request_states
    assert s.runner.session.active_response_id is None and s.runner.session.epoch == 1


@pytest.mark.parametrize("mode", ["close", "runtime", "expire", "shutdown"])
async def test_teardown_retires_all_private_requests(opened, mode):
    s = await opened()
    states = await s.start()
    manager = s.orch.session_manager
    if mode == "close":
        assert (await _close(s.orch, s.rpc)).ok
    elif mode == "runtime":
        await s.runner._close_from_runtime("test")
        assert (await asyncio.wait_for(s.output.get(), 2)).event.type == "session.closed"
    elif mode == "expire":
        await manager._close_runner(s.runner, kind="expired", reason="test")
    else:
        await manager.shutdown()
    assert s.controller._closed and s.controller._turn._task is None and not s.controller._replies._tasks
    assert not s.private_request_ids()
    assert all(state.request_id not in s.orch.request_states for state in states.values())
