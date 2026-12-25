# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerConfig
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    build_assistant_text,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.talker_input import SophonTalkerInput, TalkerTextAppend

pytest_plugins = ("tests.model_executor.models.qwen3_tts.test_streaming_tokenizer",)
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stream(spec, *, voice="Chelsie", max_model_len=64):
    config = Qwen3TTSTalkerConfig(spk_id={"chelsie": 3067}, codec_language_id={}, spk_is_dialect={})
    return SophonTalkerInput(spec, config, voice=voice, max_model_len=max_model_len)


def _check_exact(spec, tokenizer, chunks):
    stream = _stream(spec)
    prompt = None
    deltas = []
    for chunk in (*chunks, ""):
        update = stream.push(chunk, final=not chunk)
        if update is None:
            continue
        if isinstance(update, TalkerTextAppend):
            deltas.append(update)
        else:
            assert prompt is None
            prompt = update
    assert prompt is not None
    assert prompt["prompt_token_ids"] == [1] * 9
    info = prompt["additional_information"]
    assert info["task_type"] == ["CustomVoice"] and info["speaker"] == ["chelsie"]
    assert info["non_streaming_mode"] == [False]
    initial = info["input_stream"]
    assert not initial["final"] and deltas[-1].final and not any(delta.final for delta in deltas[:-1])
    assert info[PRECOMPUTED_TEXT_IDS_KEY] == [spec.header_ids + initial["token_ids"] + spec.footer_ids]
    ids = initial["token_ids"] + [token for delta in deltas for token in delta.token_ids]
    expected = tokenizer.encode(build_assistant_text("".join(chunks)), add_special_tokens=False)
    assert ids == expected[len(spec.header_ids) : -len(spec.footer_ids)]
    with pytest.raises(RuntimeError, match="already ended"):
        stream.push("extra")


@pytest.mark.parametrize("chunks", [("Get the ", "trust now"), ("自动", "驾驶", "系统正在", "运行。")])
def test_incremental_text_matches_complete_encoding(spec, tokenizer, chunks):
    _check_exact(spec, tokenizer, chunks)


def test_package_talker_tokenizer_matches_complete_encoding(real_spec, real_tokenizer):
    _check_exact(real_spec, real_tokenizer, ("The result is ", "81.8. ", "自动", "驾驶正在运行。接", "下来继续"))


def test_empty_and_short_inputs_submit_only_when_ready(spec):
    stream = _stream(spec)
    assert stream.push(" ") is None
    assert stream.push("", final=True) is None
    stream = _stream(spec)
    assert stream.push("") is None
    prompt = stream.push("A", final=True)
    assert prompt["additional_information"]["input_stream"]["final"]
    assert prompt["additional_information"]["input_stream"]["token_ids"]


def test_unknown_voice_and_exhausted_prompt_capacity_fail(spec):
    with pytest.raises(ValueError, match="Unknown Sophon Talker voice"):
        _stream(spec, voice="unknown")
    stream = _stream(spec, max_model_len=9)
    with pytest.raises(ValueError, match="no room for generation"):
        stream.push("Short", final=True)
