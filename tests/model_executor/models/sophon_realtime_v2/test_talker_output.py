# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import pytest_asyncio
import torch

from tests.engine.test_duplex_orchestrator import SESSION_ID, _build, _close, _open, _submit
from tests.entrypoints.duplex.test_duplex_serving import FakeOmni, _handler
from tests.entrypoints.duplex.test_duplex_serving import _open as open_transport
from vllm_omni.engine.duplex.commands import AudioWritten
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import ReceiptedAudioDelta
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerConfig
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import build_assistant_text
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.realtime_reply import SophonRealtimeReply
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.talker_input import SophonTalkerInput
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.talker_output import SophonTalkerOutput

pytest_plugins = ("tests.model_executor.models.qwen3_tts.test_streaming_tokenizer",)
pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def pipeline(mocker, request):
    orch, clients, rpc, _ = _build(stages=3)
    try:
        buffer = DuplexOutputBuffer(max_bytes=65536, max_events=64)
        modalities = getattr(request, "param", ("text",))
        if "audio" in modalities:
            mocker.patch(
                "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.resolve_default_ref_audio",
                return_value=(np.zeros(16000, dtype=np.float32), 16000),
            )
        assert (await _open(orch, rpc, output_buffer=buffer, modalities=modalities)).ok
        for expected in ("session.created", "session.updated"):
            assert (await asyncio.wait_for(buffer.get(), 2)).type == expected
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
            buffer=buffer,
            config=config,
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


@pytest.mark.parametrize("phase", ["submit", "append", "drain", "segment"])
async def test_cancel_retires_both_stages_and_drops_late_audio(pipeline, spec, mocker, phase):
    p = pipeline
    output = p.create(spec)
    blocked = asyncio.Event()
    stopped = asyncio.Event()
    waiting_on_codec = phase in ("drain", "segment")
    if not waiting_on_codec:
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
        work = asyncio.create_task(output.flush_segment() if phase == "segment" else output.finish())
    if waiting_on_codec:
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
    assert waiting_on_codec or stopped.is_set()
    cleanup.assert_any_await([rid], abort=True)
    assert rid not in p.runner.session.resource_request_ids() and rid not in p.orch.request_states
    if not waiting_on_codec:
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


async def _through(buffer, event_type):
    seen = []
    async with asyncio.timeout(2):
        while True:
            event = await buffer.get()
            seen.append(event)
            if event.type == event_type:
                return seen


def _realtime(p, spec):
    return SophonRealtimeReply(
        p.runner,
        lambda: SophonTalkerInput(spec, p.config, voice="chelsie", max_model_len=64),
        encode_audio=encode_audio,
        timeout_s=5,
    )


@pytest.mark.parametrize("pipeline", [("audio", "text")], indirect=True)
async def test_realtime_writes_first_and_terminal_delta_once(pipeline, spec, mocker):
    p = pipeline
    output = _realtime(p, spec)
    text = "Get the trust now"
    await output.append(text)
    rid = p.clients[1].add_request_calls[0][0].request_id
    state = p.orch.request_states[rid]
    prefix = await _through(p.buffer, "response.output_audio_transcript.delta")
    assert prefix[0].type == "response.created"
    assert prefix[-1].to_realtime()["delta"] == text
    empty = torch.empty(0, dtype=torch.int16)
    await p.orch._route_output(2, 0, _codec(rid, empty), state, None)
    await p.orch._route_output(2, 0, _codec(rid, [empty, torch.tensor([1, -2], dtype=torch.int16)]), state, None)
    first = (await _through(p.buffer, "response.output_audio.delta"))[-1]
    assert isinstance(first, ReceiptedAudioDelta)
    assert first.audio == b"\x01\x00\xfe\xff" and first.write_sequence == 1
    assert first.response_id == output.response_id and output.sent_seconds == 0

    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await open_transport(handler, omni)

    # The actual transport sender writes the event; forward its typed receipt to the real runner.
    async def submit(command):
        handle.commands.append(command)
        p.runner.submit(command)

    mocker.patch.object(handle, "submit", side_effect=submit)
    mocker.patch.object(handle, "output_guard", side_effect=p.buffer.guard)
    try:
        await handler._send_event(handle.session_id, first, handle=handle)
        async with asyncio.timeout(2):
            while output.sent_seconds == 0:
                await asyncio.sleep(0)
        assert output.sent_seconds == 2 / 24000
        finish = asyncio.create_task(output.finish())
        assert (await asyncio.wait_for(p.updates.get(), 2)).final
        await p.emit(state, 1, finished=True)
        await p.orch._route_output(2, 0, _codec(rid, torch.tensor([3], dtype=torch.int16), finished=True), state, None)
        await asyncio.wait_for(finish, 2)
        assert output.sent_seconds == 2 / 24000 and p.runner.session.active_response_id is None
        assert p.runner.out.write_receipts.bound
        tail = (await _through(p.buffer, "response.output_audio.delta"))[-1]
        assert isinstance(tail, ReceiptedAudioDelta)
        assert tail.write_sequence == 2 and tail.audio == b"\x03\x00"
        await handler._send_event(handle.session_id, tail, handle=handle)
        done = await _through(p.buffer, "response.done")
        assert [event.type for event in done].count("response.output_audio.done") == 1
        assert done[-1].to_realtime()["response"]["status"] == "completed"
        assert isinstance(handle.commands[-1], AudioWritten)
        await _submit(p.orch, handle.commands[-1])
        assert output.sent_seconds == 3 / 24000 and not p.runner.out.write_receipts.bound
        assert rid not in p.orch.request_states
        assert p.runner.session.playback.committed_ms == 0
    finally:
        ws.disconnect()
        await asyncio.wait_for(task, 2)


@pytest.mark.parametrize("pipeline", [("audio", "text")], indirect=True)
async def test_realtime_flushes_two_segments_under_one_response(pipeline, spec):
    p = pipeline
    output = _realtime(p, spec)
    response_id = output.response_id
    await output.flush_segment()  # An idle flush never opens a worker request.
    seen = []
    requests = []
    for seq, text in enumerate(("Get the trust now.", " Hello again."), 1):
        await output.append(text)
        assert len(p.clients[1].add_request_calls) == seq
        rid = p.clients[1].add_request_calls[-1][0].request_id
        requests.append(rid)
        state = p.orch.request_states[rid]
        drain = asyncio.create_task(output.flush_segment() if seq == 1 else output.finish())
        final = await asyncio.wait_for(p.updates.get(), 2)
        assert final.final and final.request_id == rid
        await p.emit(state, 1, finished=True)
        await p.orch._route_output(
            2, 0, _codec(rid, torch.tensor([seq], dtype=torch.int16), finished=True), state, None
        )
        await asyncio.wait_for(drain, 2)
        seen.extend(await _through(p.buffer, "response.output_audio.delta"))
        assert seen[-1].response_id == response_id and seen[-1].write_sequence == seq
        p.runner.out.write_receipts.receive(
            AudioWritten(response_id=response_id, epoch=p.runner.session.epoch, sequence=seq, samples=1, sent_at=seq)
        )
        assert output.sent_seconds == seq / 24000 and rid not in p.orch.request_states
        if seq == 1:
            assert p.runner.session.active_response_id == response_id
            assert p.runner.out.write_receipts.bound
            await p.orch._route_output(2, 0, _codec(rid, torch.tensor([99], dtype=torch.int16)), state, None)
            await output.flush_segment()  # Repeated flush is a no-op.
    seen.extend(await _through(p.buffer, "response.done"))
    assert len(set(requests)) == 2 and p.updates.empty()
    assert [e.audio for e in seen if isinstance(e, ReceiptedAudioDelta)] == [b"\x01\x00", b"\x02\x00"]
    for kind in ("response.created", "response.output_audio.done", "response.done"):
        assert sum(e.type == kind for e in seen) == 1
    assert seen[-1].to_realtime()["response"]["status"] == "completed"


def _codec(rid, audio, *, finished=False):
    return SimpleNamespace(
        request_id=rid, finished=finished, multimodal_output={"model_outputs": audio, "sr": torch.tensor(24000)}
    )


@pytest.mark.parametrize("pipeline", [("audio", "text")], indirect=True)
@pytest.mark.parametrize("failed", [False, True])
async def test_realtime_aborted_reply_invalidates_queued_audio_and_late_receipts(pipeline, spec, failed):
    p = pipeline
    old = _realtime(p, spec)
    await old.append("Get the trust now")
    rid = p.clients[1].add_request_calls[0][0].request_id
    state = p.orch.request_states[rid]
    result = _codec(rid, torch.zeros(24))
    await p.orch._route_output(2, 0, result, state, None)
    old.abort(failed=failed)
    await p.orch._route_output(2, 0, result, state, None)
    events = await _through(p.buffer, "response.done")
    assert not any(isinstance(event, ReceiptedAudioDelta) for event in events)
    assert events[-1].to_realtime()["response"]["status"] == ("failed" if failed else "cancelled")
    new = _realtime(p, spec)
    # Give the new binding a sequence 1 too: only the response ID distinguishes the stale receipt.
    await new.append("Get the trust now")
    new_id = p.clients[1].add_request_calls[-1][0].request_id
    await p.orch._route_output(2, 0, _codec(new_id, torch.zeros(24)), p.orch.request_states[new_id], None)
    receipt = AudioWritten(response_id=old.response_id, epoch=p.runner.session.epoch, sequence=1, samples=24, sent_at=1)
    p.runner.out.write_receipts.receive(receipt)
    p.runner.out.write_receipts.receive(replace(receipt, response_id=new.response_id, epoch=receipt.epoch + 1))
    assert old.sent_seconds == new.sent_seconds == 0
    p.runner.out.write_receipts.receive(replace(receipt, response_id=new.response_id))
    assert new.sent_seconds == 0.001
    new.abort(failed=False)


async def test_realtime_text_only_does_not_open_talker(pipeline):
    p = pipeline

    def no_talker():
        pytest.fail("Text-only reply opened a Talker")

    output = SophonRealtimeReply(p.runner, no_talker, encode_audio=encode_audio, timeout_s=5)
    await output.append("Hello")
    await output.finish()
    events = await _through(p.buffer, "response.done")
    assert events[0].type == "response.created"
    text = [event for event in events if event.type == "response.output_text.delta"]
    assert len(text) == 1 and text[0].to_realtime()["delta"] == "Hello"
    assert not any(event.type.startswith("response.output_audio") for event in events)
    assert not p.runner.out.write_receipts.bound and not p.clients[1].add_request_calls
