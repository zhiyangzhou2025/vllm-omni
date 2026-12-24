# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.engine import FinishReason

from tests.engine.test_duplex_orchestrator import SESSION_ID, _build, _close, _open
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine import OmniEngineCoreOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _start(runner, seen, *, stop=False, timeout_s=2.0):
    def collect(output):
        seen.append(output.text)
        return stop

    return runner.private_stages.start(
        stage_id=0,
        prompt={"prompt_token_ids": [1, 2]},
        sampling_params=SamplingParams(max_tokens=3),
        timeout_s=timeout_s,
        on_output=collect,
    )


async def _output(orchestrator, state, text="private", *, finished=False, stage_id=0):
    output = SimpleNamespace(request_id=state.request_id, text=text, finished=finished)
    await orchestrator._route_output(stage_id, 0, output, state, None)


@pytest.mark.parametrize("early_stop", [False, True])
async def test_private_stages_consume_stream_before_submit_returns(mocker, early_stop):
    orchestrator, _, rpc, public = _build(stages=2)
    await _open(orchestrator, rpc)
    runner = orchestrator.session_manager.runners[SESSION_ID]
    heard = []
    partial = mocker.spy(orchestrator.plugin, "plan_partial_stage_output")
    projected = mocker.spy(runner, "on_stage_output")
    cleanup = mocker.spy(orchestrator, "cleanup")
    submit = orchestrator.submit

    async def submit_with_output(submission):
        result = await submit(submission)
        context = submission.context
        assert context.stage_id == context.final_stage_id == 0
        assert context.private_output and not submission.resumable
        state = orchestrator.request_states[context.request_id]
        await _output(orchestrator, state, "wrong stage", stage_id=1)
        await _output(orchestrator, state, "first")
        await _output(orchestrator, state, "last", finished=True)
        return result

    mocker.patch.object(orchestrator, "submit", side_effect=submit_with_output)
    try:
        await _start(runner, heard, stop=early_stop)
        assert heard == (["first"] if early_stop else ["first", "last"])
        partial.assert_not_called()
        projected.assert_not_called()
        cleanup.assert_awaited_once()
        assert cleanup.await_args.kwargs == {"abort": early_stop}
        assert not any(state.private_output for state in orchestrator.request_states.values())
        assert not any(".r.private-" in rid for rid in runner.session.resource_request_ids())
        assert public.empty()
    finally:
        await orchestrator.session_manager.shutdown()


async def test_private_terminal_error_does_not_close_or_emit(mocker):
    orchestrator, _, rpc, public = _build()
    await _open(orchestrator, rpc)
    runner = orchestrator.session_manager.runners[SESSION_ID]
    submit = orchestrator.submit

    async def submit_with_error(submission):
        result = await submit(submission)
        rid = result.request_id
        assert await orchestrator._report_duplex_session_request_error(
            0,
            0,
            OmniEngineCoreOutput(
                request_id=rid, new_token_ids=[], finish_reason=FinishReason.ERROR, stop_reason="test"
            ),
            orchestrator.request_states[rid],
        )
        return result

    mocker.patch.object(orchestrator, "submit", side_effect=submit_with_error)
    try:
        heard = []
        with pytest.raises(RuntimeError, match="^test$"):
            await _start(runner, heard)
        assert heard == []
        assert not runner.closing
        assert public.empty()
        assert not any(state.private_output for state in orchestrator.request_states.values())
    finally:
        await orchestrator.session_manager.shutdown()


async def test_private_output_isolated_by_request_session_and_fence(mocker):
    orchestrator, _, rpc, public = _build(replicas=2, runtime_config=DuplexSessionRuntimeConfig(max_sessions=2))
    assert (await _open(orchestrator, rpc)).ok
    assert (await _open(orchestrator, rpc, session_id="other-session")).ok
    runners = orchestrator.session_manager.runners
    submitted = asyncio.Queue()
    submit = orchestrator.submit

    async def notice_submit(submission):
        result = await submit(submission)
        submitted.put_nowait(orchestrator.request_states[result.request_id])
        return result

    mocker.patch.object(orchestrator, "submit", side_effect=notice_submit)
    try:
        first = []
        second = []
        task1 = _start(runners[SESSION_ID], first)
        task2 = _start(runners["other-session"], second)
        states = {}
        for _ in range(2):
            state = await asyncio.wait_for(submitted.get(), timeout=2)
            states[state.session_id] = state
        old, current = states[SESSION_ID], states["other-session"]
        runners[SESSION_ID].session.turn_id += 1
        await _output(orchestrator, old, "old", finished=True)
        await _output(orchestrator, current, "current", finished=True)
        with pytest.raises(asyncio.CancelledError):
            await task1
        await task2
        assert first == []
        assert second == ["current"]
        assert public.empty()
        assert not any(state.private_output for state in orchestrator.request_states.values())
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.parametrize("close", [False, True])
async def test_private_cancel_joins_uncertain_submission_before_cleanup(mocker, close):
    orchestrator, _, rpc, _ = _build()
    await _open(orchestrator, rpc)
    runner = orchestrator.session_manager.runners[SESSION_ID]
    submitting = asyncio.Event()
    order = []

    async def blocked_submit(submission):
        submitting.set()
        try:
            await asyncio.Future()
        finally:
            order.append("submit-cancelled")

    cleanup = orchestrator.cleanup

    async def observed_cleanup(request_ids, *, abort=False):
        assert abort
        order.append("cleanup")
        await cleanup(request_ids, abort=abort)

    mocker.patch.object(orchestrator, "submit", side_effect=blocked_submit)
    mocker.patch.object(orchestrator, "cleanup", side_effect=observed_cleanup)
    try:
        heard = []
        task = _start(runner, heard)
        await asyncio.wait_for(submitting.wait(), timeout=2)
        state = next(state for state in orchestrator.request_states.values() if state.private_output)
        if close:
            await _close(orchestrator, rpc)
        else:
            task.cancel()
            await _output(orchestrator, state, "cancelled", finished=True)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert order[:2] == ["submit-cancelled", "cleanup"]
        assert not any(state.private_output for state in orchestrator.request_states.values())
        assert not any(".r.private-" in rid for rid in runner.session.resource_request_ids())
        assert heard == []
    finally:
        await orchestrator.session_manager.shutdown()
