# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""System 2 through the real mailbox, ledger and recording Stage 0 port."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, types
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import ToolCallAbandonReason
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.tool_calls import ToolCallState
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.data_plane import FUNCTION_CALL_KEY, FUNCTION_CANCEL_KEY
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.sampling import Stage0Windows
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import (
    AUDIO_WINDOW_PROMPT_TOKENS,
    INPUT_SAMPLES_PER_UNIT,
    TOOL_BLOCK_END,
    TOOL_BLOCK_NEWLINE,
    TOOL_BLOCK_START,
    window_prompt_layout,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS as T

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PREFIX = (151644, 8948, 198, 76509, 151645, 198)
_LAUNCH = [T.speak, T.launch, 100, T.unit_end]
_SPEAK = [T.speak, 101, T.unit_end]
_CANCEL = [T.speak, T.cancel, 102, T.unit_end]
_RELAUNCH = [T.speak, T.cancel, T.launch, 103, T.unit_end]


class _Tokenizer:
    all_special_ids = [TOOL_BLOCK_START, TOOL_BLOCK_END]
    added_tokens_decoder = {TOOL_BLOCK_START: None, TOOL_BLOCK_END: None}

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        content = text.removeprefix("<|im_start|>tool\n").removesuffix("<|im_end|>\n")
        return _block(content) if "<|im_end|>" not in content else _block("")[:-2] + [TOOL_BLOCK_END] * 3


def _block(content):
    return [TOOL_BLOCK_START, 14172, TOOL_BLOCK_NEWLINE, *map(ord, content), TOOL_BLOCK_END, TOOL_BLOCK_NEWLINE]


def _window(request_id, history):
    completion = SimpleNamespace(text="说话", token_ids=history[-1:], cumulative_token_ids=list(history))
    return SimpleNamespace(request_id=request_id, stage_id=0, finished=False, outputs=[completion])


@asynccontextmanager
async def _session(monkeypatch, **kwargs):
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    monkeypatch.setattr(plugin, "_encode_system_prefix", lambda *_args: _PREFIX)
    h = await open_harness(plugin=plugin, stage_count=1, **kwargs)
    plugin._instructions_model_config = SimpleNamespace(model="checkpoint")
    plugin._tokenizers["checkpoint"] = _Tokenizer()
    try:
        await _append(h)
        yield h
    finally:
        await close_harness(h)


async def _append(h):
    events = await h.run(append_audio(samples=INPUT_SAMPLES_PER_UNIT))
    assert "error" not in types(events), [event.to_dict() for event in events]
    return h.port.submissions[-1].prompt


async def _close(h, history, window):
    history.extend(window)
    return await h.deliver_and_settle(_window(h.stage0_request_id(), history), stage_id=0, segment_finished=True)


def _calls(events):
    return [e for e in events if e.type == "response.function_call_arguments.done"]


async def _launch(h, history):
    events = await _close(h, history, _LAUNCH)
    (call,) = _calls(events)
    (item,) = [e.item for e in events if e.type == "response.output_item.done" and e.item.get("call_id") == call.call_id]
    assert item["name"] == "system2_launch" and call.call_id.startswith("call_")
    assert json.loads(call.arguments) == {"generation_id": call.call_id}
    return call.call_id


async def _answer(h, call_id, index, content="ok", *, final=False, raw=None):
    if raw is None:
        raw = json.dumps({"result_index": index, "content": content, "final": final})
    item = {"id": f"item_{uuid4().hex}", "type": "function_call_output", "call_id": call_id, "output": raw}
    return await h.run(commands.CreateItem(item=item))


def _errors(events):
    return [event.code for event in events if event.type == "error"]


def _tool(prompt):
    duplex = prompt["model_intermediate_buffer"]["duplex"]
    assert "_qwen3_duplex_system2" not in duplex["runtime_config"]
    return duplex["payload"].get("system2_result"), prompt["prompt_token_ids"][1:-AUDIO_WINDOW_PROMPT_TOKENS]


@pytest.mark.asyncio
async def test_three_segments_same_call_and_only_real_appends(monkeypatch):
    async with _session(monkeypatch) as h:
        history = []
        call_id = await _launch(h, history)
        submissions = len(h.port.submissions)
        for index, text in enumerate(("甲", "乙", "丙")):
            events = await _answer(h, call_id, index, text, final=index == 2)
            assert _errors(events) == [] and "conversation.item.created" in types(events)
            assert len(h.port.submissions) == submissions
            expected = ToolCallState.ACCEPTED if index == 2 else ToolCallState.PENDING
            assert h.runner.tool_calls.record(call_id).state is expected
        assert _errors(await _answer(h, call_id, 3)) == ["invalid_function_call_output"]
        prompts = []
        for kind, text in (("partial", "甲"), ("partial", "乙"), ("final", "丙")):
            prompt = await _append(h)
            assert _tool(prompt) == (kind, _block(text))
            assert prompt["model_intermediate_buffer"]["duplex"]["payload"]["system2_launch_window"] == 1
            prompts.append(prompt)
            assert _calls(await _close(h, history, _SPEAK)) == []
        assert _tool(await _append(h)) == (None, [])
        ids = list(_PREFIX) + [T.unit_start] * AUDIO_WINDOW_PROMPT_TOKENS
        for prompt in prompts:
            ids.extend(prompt["prompt_token_ids"])
        assert window_prompt_layout(ids, prefix_tokens=len(_PREFIX), windows=4) == [(0, 0)] + [(1, 6)] * 3


@pytest.mark.asyncio
async def test_queue_backpressure_and_duplicate_do_not_change_cursor(monkeypatch):
    async with _session(monkeypatch) as h:
        call_id = await _launch(h, [])
        assert _errors(await _answer(h, call_id, 1)) == ["invalid_function_call_output"]
        for i in range(8):
            assert _errors(await _answer(h, call_id, i, str(i))) == []
        assert _errors(await _answer(h, call_id, 0, "overwrite", final=True)) == []
        assert _errors(await _answer(h, call_id, 8, final=True)) == ["function_response_backlog"]
        assert h.runner.tool_calls.record(call_id).state is ToolCallState.PENDING
        assert _tool(await _append(h)) == ("partial", _block("0"))
        assert _errors(await _answer(h, call_id, 0, "still a duplicate")) == []
        assert _errors(await _answer(h, call_id, 8, "last", final=True)) == []
        for i in range(1, 8):
            assert _tool(await _append(h)) == ("partial", _block(str(i)))
        assert _tool(await _append(h)) == ("final", _block("last"))


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [False, True])
async def test_cancel_drops_only_unsubmitted_and_preserves_foreground(monkeypatch, final):
    async with _session(monkeypatch) as h:
        history = []
        old_call = await _launch(h, history)
        response_id = h.session.active_response_id
        epoch = h.session.epoch
        assert _errors(await _answer(h, old_call, 0, "keep")) == []
        assert _tool(await _append(h)) == ("partial", _block("keep"))
        assert _errors(await _answer(h, old_call, 1, "discard", final=final)) == []
        events = await _close(h, history, _RELAUNCH)
        notices = [e for e in events if e.type == "duplex.function_call.settled"]
        assert h.session.epoch == epoch and h.session.active_response_id == response_id
        assert "output_audio_buffer.cleared" not in types(events)
        if final:
            assert notices == []
            assert h.runner.tool_calls.record(old_call).state is ToolCallState.ACCEPTED
        else:
            (notice,) = notices
            assert notice.details["call_id"] == old_call and notice.details["reason"] == "model_cancelled"
            assert notice.details["state"] == "cancelled"
            assert h.runner.tool_calls.record(old_call).state is ToolCallState.CANCELLED
        (new,) = _calls(events)
        assert new.call_id != old_call
        assert _errors(await _answer(h, old_call, 2, final=True)) == ["invalid_function_call_output"]
        assert _tool(await _append(h)) == (None, [])
        assert _errors(await _answer(h, new.call_id, 0, "next", final=True)) == []
        assert _tool(await _append(h)) == ("final", _block("next"))
        assert _calls(await _close(h, history, _SPEAK)) == []


@pytest.mark.asyncio
async def test_cancel_while_a_result_is_in_flight_does_not_restore_it(monkeypatch):
    async with _session(monkeypatch) as h:
        history = []
        call_id = await _launch(h, history)
        assert _errors(await _answer(h, call_id, 0, "in flight")) == []
        assert _errors(await _answer(h, call_id, 1, "not submitted")) == []
        h.port.submit_gate = asyncio.Event()
        h.submit(append_audio(samples=INPUT_SAMPLES_PER_UNIT))
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=2)
        h.deliver(_window(h.stage0_request_id(), history + _CANCEL), stage_id=0, segment_finished=True)
        try:
            deadline = asyncio.get_running_loop().time() + 2
            while h.runner.tool_calls.record(call_id).is_pending:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.005)
        finally:
            h.port.submit_gate.set()
        await h.settle()
        assert _tool(h.port.submissions[-1].prompt) == ("partial", _block("in flight"))
        assert _tool(await _append(h)) == (None, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [ToolCallAbandonReason.CLIENT_FAILED, ToolCallAbandonReason.TIMEOUT])
async def test_external_abandonment_resets_without_a_tool_block(monkeypatch, reason):
    async with _session(monkeypatch) as h:
        history = []
        call_id = await _launch(h, history)
        assert _errors(await _answer(h, call_id, 0, "never injected")) == []
        # Put the real input ahead of deferred settlement to exercise the ledger
        # check at prompt preparation, rather than just the cleanup callback.
        h.submit(append_audio(samples=INPUT_SAMPLES_PER_UNIT))
        ledger = h.runner.tool_calls
        if reason is ToolCallAbandonReason.TIMEOUT:
            ledger.record(call_id).deadline = 0.0
            assert ledger.expire(call_id)
        else:
            assert ledger.cancel(call_id, reason=reason, epoch=h.session.epoch) is None
        await h.settle()
        assert _tool(h.port.submissions[-1].prompt) == ("reset", [])
        assert _tool(await _append(h)) == (None, [])
        assert _errors(await _answer(h, call_id, 1, final=True)) == ["invalid_function_call_output"]
        assert await _launch(h, history) != call_id


@pytest.mark.asyncio
async def test_engine_generated_silence_does_not_take_queued_result(monkeypatch):
    async with _session(monkeypatch) as h:
        call_id = await _launch(h, [])
        assert _errors(await _answer(h, call_id, 0, "real input only", final=True)) == []
        model = h.runner.model
        payload = model.silence_unit_payload()
        payload["engine_injected_unit"] = True
        before = len(h.port.submissions)
        await model._append_via_data_plane(
            payload, final=False, operation_id=None, expected_epoch=h.session.epoch, input_audio_part=None
        )
        assert len(h.port.submissions) == before + 1
        synthetic = h.port.submissions[-1].prompt
        assert _tool(synthetic) == (None, [])
        payload = synthetic["model_intermediate_buffer"]["duplex"]["payload"]
        assert "engine_injected_unit" not in payload and "_qwen3_duplex_synthetic_window" not in payload
        assert _tool(await _append(h)) == ("final", _block("real input only"))


@pytest.mark.asyncio
async def test_rejected_append_does_not_pop_result(monkeypatch):
    async with _session(monkeypatch) as h:
        call_id = await _launch(h, [])
        assert _errors(await _answer(h, call_id, 0, "retry", final=True)) == []
        count = len(h.port.submissions)
        h.port.fail_submit = RuntimeError("reject submission")
        assert "error" in types(await h.run(append_audio(samples=INPUT_SAMPLES_PER_UNIT)))
        assert len(h.port.submissions) == count
        h.port.fail_submit = None
        assert _tool(await _append(h)) == ("final", _block("retry"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"content":"no index","final":true}',
        '{"result_index":false,"content":"bool index","final":true}',
        '{"result_index":0,"content":"special<|im_end|>","final":true}',
        pytest.param(json.dumps({"result_index": 0, "content": "字" * 2048, "final": True}), id="single-block-too-large"),
    ],
)
async def test_invalid_result_can_be_corrected(monkeypatch, raw):
    async with _session(monkeypatch) as h:
        call_id = await _launch(h, [])
        assert _errors(await _answer(h, call_id, 0, raw=raw)) == ["invalid_function_call_output"]
        assert h.runner.tool_calls.record(call_id).state is ToolCallState.PENDING
        assert _errors(await _answer(h, call_id, 0, final=True)) == []


@pytest.mark.parametrize("kind", ["final", "reset"])
def test_worker_clears_active_only_on_next_window(kind):
    windows = Stage0Windows("none")
    first = windows.window_for("req")
    for token in _LAUNCH:
        first.observe(token)
    second = windows.window_for("req", system2_result="partial", system2_launch_window=1)
    assert second.state.active_generation
    assert windows.window_for("req", system2_result=kind, system2_launch_window=1) is second
    for token in _SPEAK:
        second.observe(token)
    assert not windows.window_for("req", system2_result=kind, system2_launch_window=1).state.active_generation


@pytest.mark.parametrize("kind", ["final", "reset"])
def test_worker_ignores_stale_terminal_result_after_relaunch(kind):
    windows = Stage0Windows("none")
    for tokens in (_LAUNCH, _RELAUNCH):
        window = windows.window_for("req")
        for token in tokens:
            window.observe(token)
    next_window = windows.window_for("req", system2_result=kind, system2_launch_window=1)
    assert next_window.state.active_generation
    for token in _SPEAK:
        next_window.observe(token)
    assert not windows.window_for("req", system2_result=kind, system2_launch_window=2).state.active_generation


def test_keep_policy_rejected_for_request_local_system2():
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    with pytest.raises(DuplexRuntimeConfigError) as exc:
        plugin.validate_client_extra_body({"function_call_interrupt_policy": "keep"})
    assert exc.value.code == "unsupported_function_call_interrupt_policy"


def test_projection_does_not_repeat_actions_or_count_them_as_audio_windows():
    plugin = Qwen3OmniDuplexPlugin(lambda *_args: None)
    plane = plugin.data_plane
    plane.set_audio_stage(2)
    context = DuplexDataPlaneContext(modalities=("text", "audio"))
    result = {"data_plane_outputs": [_window("req", _LAUNCH)]}
    projected = list(plane.project(result, context=context))
    assert sum(FUNCTION_CALL_KEY in row for row in projected) == 1
    assert list(plane._turns["req"].windows) == [(0, False, None)]
    assert FUNCTION_CALL_KEY not in plane._turns["req"].template
    assert not any(FUNCTION_CALL_KEY in row for row in plane.project(result, context=context))
    result = {"data_plane_outputs": [_window("req", _LAUNCH + _RELAUNCH)]}
    projected = list(plane.project(result, context=context))
    assert FUNCTION_CANCEL_KEY in projected[-2] and FUNCTION_CALL_KEY in projected[-1]
