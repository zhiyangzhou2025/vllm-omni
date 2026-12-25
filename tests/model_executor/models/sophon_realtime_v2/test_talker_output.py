# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import time
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.engine.test_duplex_orchestrator import SESSION_ID, _build, _close, _open
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerConfig
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import build_assistant_text
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.talker_input import SophonTalkerInput
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.talker_output import SophonTalkerOutput

pytest_plugins = ("tests.model_executor.models.qwen3_tts.test_streaming_tokenizer",)
pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def pipeline(mocker):
    orch, clients, rpc, _ = _build(stages=3)
    try:
        assert (await _open(orch, rpc)).ok
        orch.async_chunk = True
        clients[2].custom_process_input_func = None
        runner = orch.session_manager.runners[SESSION_ID]
        updates = asyncio.Queue()
        mocker.patch.object(clients[1], "append_text_async", create=True, new=mocker.AsyncMock(side_effect=updates.put))
        config = Qwen3TTSTalkerConfig(spk_id={"chelsie": 3067}, codec_language_id={}, spk_is_dialect={})
        audio, text, aborted = [], [], []

        def create(spec):
            return SophonTalkerOutput(
                runner.text_streams,
                SophonTalkerInput(spec, config, voice="chelsie", max_model_len=64),
                timeout_s=5,
                on_text=text.append,
                on_audio=lambda output: audio.append(getattr(output, "chunk", "terminal")),
                on_abort=aborted.append,
            )

        async def emit(state, stage, chunk=None, *, finished=False):
            result = SimpleNamespace(request_id=state.request_id, chunk=chunk, finished=finished)
            await orch._route_output(stage, 0, result, state, None)

        yield SimpleNamespace(
            orch=orch,
            clients=clients,
            rpc=rpc,
            runner=runner,
            updates=updates,
            create=create,
            emit=emit,
            audio=audio,
            text=text,
            aborted=aborted,
        )
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("first_terminal", [1, 2])
async def test_two_stage_drain_and_exact_text(pipeline, spec, tokenizer, first_terminal):
    p = pipeline
    output = p.create(spec)
    clauses = [" ", "Get the ", "trust now"]
    await output.append(clauses[0])
    assert not p.clients[1].add_request_calls
    for clause in clauses[1:]:
        await output.append(clause)
    assert p.text == clauses
    assert len(p.clients[1].add_request_calls) == len(p.clients[2].add_request_calls) == 1
    entry, decoder = (client.add_request_calls[0][0] for client in p.clients[1:])
    rid = entry.request_id
    assert decoder.request_id == rid and not entry.resumable and not decoder.resumable
    initial = deserialize_additional_information(entry.additional_information)["input_stream"]
    assert not initial["final"]
    assert "input_stream" not in deserialize_additional_information(decoder.additional_information)
    state = p.orch.request_states[rid]
    await p.emit(state, 2, "first")
    assert p.audio == ["first"] and output.sent_seconds == 0
    output.note_sent(191976, sent_at=time.monotonic())
    assert output.sent_seconds == 7.999
    output.note_sent(24, sent_at=time.monotonic())
    assert output.sent_seconds == 8 and 0 < output.remaining_seconds <= 8
    finish = asyncio.create_task(output.finish())
    ids = list(initial["token_ids"])
    while True:
        update = await asyncio.wait_for(p.updates.get(), 2)
        assert update.request_id == rid
        ids.extend(update.token_ids)
        if update.final:
            break
    expected = tokenizer.encode(build_assistant_text("".join(clauses)), add_special_tokens=False)
    assert spec.header_ids + ids + spec.footer_ids == expected
    await p.emit(state, first_terminal, "tail", finished=True)
    await asyncio.sleep(0)
    assert not finish.done()
    await p.emit(state, 3 - first_terminal, "tail", finished=True)
    await asyncio.wait_for(finish, 2)
    assert p.audio == ["first", "tail"]
    assert rid not in p.orch.request_states and rid not in p.runner.session.resource_request_ids()
    assert p.updates.empty() and not p.aborted
    with pytest.raises(RuntimeError, match="already closed"):
        await output.finish()


async def test_first_prompt_at_eof_has_no_second_final(pipeline, spec):
    p = pipeline
    output = p.create(spec)
    await output.append("A")
    assert not p.clients[1].add_request_calls
    finish = asyncio.create_task(output.finish())
    async with asyncio.timeout(2):
        while not p.clients[2].add_request_calls:
            await asyncio.sleep(0)
    entry = p.clients[1].add_request_calls[0][0]
    assert deserialize_additional_information(entry.additional_information)["input_stream"]["final"]
    state = p.orch.request_states[entry.request_id]
    await p.emit(state, 1, finished=True)
    await p.emit(state, 2, "tail", finished=True)
    await asyncio.wait_for(finish, 2)
    assert p.updates.empty() and p.audio == ["tail"]


@pytest.mark.parametrize("raw_stage", [1, 2])
async def test_unprojected_raw_terminal_can_finish_either_stage(pipeline, spec, raw_stage):
    p = pipeline
    output = p.create(spec)
    await output.append("Get the trust now")
    finish = asyncio.create_task(output.finish())
    update = await asyncio.wait_for(p.updates.get(), 2)
    assert update.final
    rid = update.request_id
    state = p.orch.request_states[rid]
    await p.emit(state, 3 - raw_stage, "tail", finished=True)
    await p.orch._finish_raw_terminal_requests(raw_stage, 0, {rid})
    await p.orch._finish_raw_terminal_requests(raw_stage, 0, {rid})
    await asyncio.wait_for(finish, 2)
    assert p.audio == (["tail"] if raw_stage == 1 else ["terminal"])
    assert rid not in p.orch.request_states


@pytest.mark.parametrize("phase", ["submit", "append", "drain"])
async def test_cancel_retires_both_stages_and_drops_late_audio(pipeline, spec, mocker, phase):
    p = pipeline
    output = p.create(spec)
    blocked = asyncio.Event()
    stopped = asyncio.Event()
    if phase != "drain":
        name = "submit" if phase == "submit" else "append_text_input"
        original = getattr(p.orch, name)

        async def suspend(*args, **kwargs):
            await original(*args, **kwargs)
            blocked.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        barrier = mocker.patch.object(p.orch, name, side_effect=suspend)
    cleanup = mocker.spy(p.orch, "cleanup")
    if phase == "submit":
        work = asyncio.create_task(output.append("Get the trust now"))
    else:
        await output.append("Get the trust now")
        work = asyncio.create_task(output.finish())
    if phase == "drain":
        assert (await asyncio.wait_for(p.updates.get(), 2)).final
    else:
        await asyncio.wait_for(blocked.wait(), 2)
    rid = p.clients[1].add_request_calls[0][0].request_id
    old = p.orch.request_states[rid]
    owned = [task for task in p.runner._background_tasks if task.get_name() == "duplex-text-stream"]
    assert len(owned) == 1
    output.abort(failed=False)
    await p.emit(old, 2, "stale")
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(work, 2)
    await asyncio.wait_for(asyncio.gather(*owned, return_exceptions=True), 2)
    assert phase == "drain" or stopped.is_set()
    cleanup.assert_any_await([rid], abort=True)
    assert rid not in p.runner.session.resource_request_ids() and rid not in p.orch.request_states
    if phase != "drain":
        mocker.stop(barrier)
    new = p.create(spec)
    await new.append("Get the trust now")
    current = p.orch.request_states[p.clients[1].add_request_calls[-1][0].request_id]
    assert current.request_id != rid
    await p.emit(old, 2, "stale", finished=True)
    await p.emit(current, 2, "current")
    assert p.audio == ["current"] and p.aborted == [False]
    assert (await _close(p.orch, p.rpc)).ok
    assert current.request_id not in p.orch.request_states


@pytest.mark.parametrize("stage", [1, 2])
async def test_failure_during_drain_reaches_reply(pipeline, spec, stage):
    p = pipeline
    output = p.create(spec)
    await output.append("Get the trust now")
    finish = asyncio.create_task(output.finish())
    update = await asyncio.wait_for(p.updates.get(), 2)
    state = p.orch.request_states[update.request_id]
    assert await p.orch._handle_forward_failure(update.request_id, stage, state, RuntimeError("worker failed"))
    with pytest.raises(RuntimeError, match="worker failed"):
        await asyncio.wait_for(finish, 2)
    assert update.request_id not in p.orch.request_states
    assert not p.audio and not p.runner.closing


async def test_stale_turn_cannot_deliver_or_append(pipeline, spec):
    p = pipeline
    output = p.create(spec)
    await output.append("Get the trust now")
    state = p.orch.request_states[p.clients[1].add_request_calls[0][0].request_id]
    p.runner.session.turn_id += 1
    await p.emit(state, 2, "stale")
    with pytest.raises(asyncio.CancelledError):
        await output.finish()
    assert not p.audio and p.updates.empty()
