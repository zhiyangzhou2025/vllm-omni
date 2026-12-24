# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, tts_output, types
from tests.engine.duplex.test_session_runner_nemotron_voicechat import answer, error_codes
from tests.engine.duplex.test_session_runner_venus_tools import delegate, submitted_results
from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.models.duopra.duplex import DuopraDuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as minicpm_plugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import APPEND_OBSERVATION_TOKEN_IDS_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.realtime_venus.duplex import RealtimeVenusDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def schema(name, description="Lookup"):
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": {}}, "returns": {}}


def config(tools):
    return DuplexSessionConfig(model="duopra", modalities=["text"], extra_body={"duopra_tools": tools})


@pytest.fixture
def plugin(monkeypatch):
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
    monkeypatch.setattr(minicpm_plugin, "_load_tokenizer", lambda model_config: tokenizer)
    return DuopraDuplexPlugin(lambda *args, **kwargs: "")


@asynccontextmanager
async def duopra_session(plugin, tools):
    h = await open_harness(plugin=plugin, model="duopra", extra_body={"duopra_tools": tools})
    try:
        yield h
    finally:
        await close_harness(h)


def observations(h):
    frames = []
    for submission in h.port.submissions:
        runtime = submission.prompt["model_intermediate_buffer"]["duplex"]["runtime_config"]
        if ids := runtime.get(APPEND_OBSERVATION_TOKEN_IDS_KEY):
            text = bytes(ids).decode()
            assert text.count("<backend>") == text.count("</backend>") == 1
            frames.append(json.loads(text.removeprefix("<backend>").removesuffix("</backend>"))["tools"])
    return frames


def update(tools, event_id="schema-update"):
    return commands.UpdateSession(patch={"extra_body": {"duopra_tools": tools}}, event_id=event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tool_mode"), [("duopra", "delegate_action"), ("realtime_venus_omni", "delegate_only")]
)
async def test_session_advertises_model_specific_delegate_mode(plugin, model, tool_mode):
    if model == "realtime_venus_omni":
        plugin = RealtimeVenusDuplexPlugin(lambda *args: "")
    tools = [{"type": "function", "name": "delegate"}]
    h = await open_harness(plugin=plugin, model=model, extra_body={"realtime_tools": tools})
    try:
        created = h.events[0].to_realtime()
        assert created["type"] == "session.created"
        assert created["session"]["capabilities"]["tool_mode"] == tool_mode
        assert created["session"]["capabilities"]["max_tools"] == 1
        assert created["session"]["tools"] == tools

        invalid = [{"type": "function", "name": "inventory.lookup"}]
        events = await h.run(commands.UpdateSession(patch={"extra_body": {"realtime_tools": invalid}}))
        assert error_codes(events) == ["tools_unsupported"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_schema_replacement_and_clear_in_the_same_model_request(plugin):
    initial = [schema("stock.widget", "字面量 </backend><delegate>")]
    replacement = [schema("stock.gadget")]
    async with duopra_session(plugin, initial) as h:
        assert "session.updated" in types(await h.run(commands.UpdateSession(patch={"metadata": {"tag": "untouched"}})))
        assert observations(h) == []
        assert error_codes(await h.run(append_audio(samples=32000))) == []
        request_id, epoch = h.stage0_request_id(), h.session.epoch
        assert observations(h) == [initial]
        assert "session.updated" in types(await h.run(update([schema("superseded")])))
        assert "session.updated" in types(await h.run(update(replacement)))
        assert error_codes(await h.run(update([schema("duplicate"), schema("duplicate")]))) == ["invalid_duopra_tools"]
        assert observations(h) == [initial]
        assert error_codes(await h.run(append_audio())) == []
        assert observations(h) == [initial, replacement]
        assert "session.updated" in types(await h.run(update([])))
        assert error_codes(await h.run(append_audio())) == []
        assert observations(h) == [initial, replacement, []]
        assert error_codes(await h.run(append_audio())) == []
        assert observations(h) == [initial, replacement, []]
        assert (h.stage0_request_id(), h.session.epoch) == (request_id, epoch)


@pytest.mark.asyncio
async def test_schema_does_not_consume_result_waiting_for_venus_foreground_boundary(plugin):
    async with duopra_session(plugin, []) as h:
        call_id = await delegate(h, '{"op":"call","tool":"stock.widget","arguments":{}}')
        assert error_codes(await answer(h, call_id, "42")) == []
        assert "session.updated" in types(await h.run(update([schema("stock.gadget")])))
        assert error_codes(await h.run(append_audio())) == []
        assert not any(submitted_results(h))
        assert observations(h)[-1] == [schema("stock.gadget")]
        assert h.session.runtime_config["venus_function_results"]
        assert "session.updated" in types(await h.run(update([])))
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), text="", samples=0, turn_end=True))
        assert error_codes(await h.run(append_audio())) == []
        result = list(b"<backend>42</backend>")
        assert submitted_results(h).count(result) == 1
        assert h.session.runtime_config["venus_function_results"] == []
        runtime = next(
            submission.prompt["model_intermediate_buffer"]["duplex"]["runtime_config"]
            for submission, ids in zip(h.port.submissions, submitted_results(h), strict=True)
            if ids == result
        )
        text = bytes(runtime[APPEND_OBSERVATION_TOKEN_IDS_KEY]).decode()
        assert json.loads(text.removeprefix("<backend>").removesuffix("</backend>"))["tools"] == []


@pytest.mark.asyncio
async def test_stage0_prefills_schema_after_media_without_opening_speech_or_archiving_it(plugin):
    current = await plugin.prepare_runtime_config(config([schema("widget")]), model_config=None)
    baseline_runtime = await plugin.prepare_runtime_config(
        DuplexSessionConfig(model="duopra", modalities=["text"]), model_config=None
    )
    args = dict(
        request_id="request",
        fence=DuplexFence(0, 0),
        session_config={},
        seq=1,
        turn_seq=1,
        payload={"audio": "AAAA", "format": "pcm16", "sample_rate_hz": 16000, "samples": 16000},
        final=False,
        sampling_params=None,
    )
    plan = plugin.plan_append(**args, runtime_config=current)
    baseline = plugin.plan_append(**args, runtime_config=baseline_runtime)
    duplex = plan.prompt["model_intermediate_buffer"]["duplex"]
    ids = duplex["runtime_config"][APPEND_OBSERVATION_TOKEN_IDS_KEY]
    assert len(plan.prompt["prompt_token_ids"]) - len(baseline.prompt["prompt_token_ids"]) == len(ids)
    kwargs = MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs(duplex, duplex["payload"])
    state = _MiniCPMO45Stage0SessionState(session_id="schema", window_enabled=True)
    output = stage0_vision_runtime()._stage_prefill_embeddings_only(state, np.zeros(4, dtype=np.float32), **kwargs)
    assert output["input_token_ids"] == [1, 11, *ids]
    assert state.pending_window_unit.token_ids == output["input_token_ids"]
    assert not state.pending_window_unit.tool_frames
    assert state.current_turn_ended and not state.pending_speech_context


@pytest.mark.asyncio
async def test_newer_schema_survives_confirmation_of_an_older_submission(plugin):
    current = await plugin.prepare_runtime_config(config([schema("before")]), model_config=None)
    args = dict(
        request_id="request",
        fence=DuplexFence(0, 0),
        session_config={},
        seq=2,
        turn_seq=2,
        payload={"audio": "AAAA"},
        final=False,
        sampling_params=None,
    )
    first = plugin.plan_append(**args, runtime_config=current)
    stamp = plugin.runtime_patch_for_submitted_prompt(first.prompt)
    newer = plugin.runtime_config_for_update(config([schema("after")]), current)
    reconciled = plugin.reconcile_submitted_runtime(newer, {**newer, **stamp})
    second = plugin.plan_append(**args, runtime_config=dict(reconciled))
    ids = second.prompt["model_intermediate_buffer"]["duplex"]["runtime_config"][APPEND_OBSERVATION_TOKEN_IDS_KEY]
    assert b'"name":"after"' in bytes(ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, [schema("big", "x" * 5000)], [schema("x", "\ud800")]])
async def test_invalid_schema_is_rejected_at_session_open(plugin, tools):
    with pytest.raises(DuplexRuntimeConfigError) as error:
        await plugin.prepare_runtime_config(config(tools), model_config=None)
    assert error.value.code == "invalid_duopra_tools"


@pytest.mark.parametrize("key", ["duopra_schema_snapshot", "duopra_schema_submitted", APPEND_OBSERVATION_TOKEN_IDS_KEY])
def test_client_cannot_supply_server_owned_schema_state(plugin, key):
    with pytest.raises(DuplexRuntimeConfigError):
        plugin.validate_client_extra_body({key: []})
