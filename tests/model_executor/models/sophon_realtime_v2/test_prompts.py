# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.prompts import (
    SophonPromptBuilder,
    SpokenTurn,
    ToolMessage,
    UserTurn,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.tool_calls import GUIDE, TGUIDE
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import turn_question

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Tokenizer:
    unk_token_id = 1

    def convert_tokens_to_ids(self, token):
        assert token == "<|audio|>"
        return 3

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return "\n".join(m["content"] for m in messages)


@pytest.fixture
def builder():
    tokenizer = _Tokenizer()
    return SophonPromptBuilder(tokenizer, "cowork template"), tokenizer


def test_turn_check_disables_thinking(builder):
    prompts, tokenizer = builder
    pcm = np.zeros(320, dtype=np.float32)
    question = turn_question()
    prompt = prompts.turn_check(question, pcm)
    assert tokenizer.messages == [{"role": "user", "content": question.prompt}]
    assert tokenizer.kwargs["chat_template"] == "cowork template"
    assert not tokenizer.kwargs["enable_thinking"]
    assert tokenizer.kwargs["add_generation_prompt"]
    assert prompt["prompt"] == question.prompt
    assert "prompt_token_ids" not in prompt
    [(audio, rate)] = prompt["multi_modal_data"]["audio"]
    assert audio is pcm and rate == 16000


def test_thinker_keeps_only_last_four_exchanges_and_audio_order(builder):
    prompts, tokenizer = builder
    clips = [np.full(320, i / 10, dtype=np.float32) for i in range(6)]
    history = [SpokenTurn(UserTurn(clip), f"Reply {i}") for i, clip in enumerate(clips[:5])]
    prompt = prompts.thinker(UserTurn(clips[5]), history, identity="Identity")
    assert tokenizer.messages[0] == {"role": "system", "content": "Identity"}
    assert [m["content"] for m in tokenizer.messages if m["role"] == "assistant"] == [
        "Reply 1",
        "Reply 2",
        "Reply 3",
        "Reply 4",
    ]
    assert [
        audio is clip and rate == 16000 for (audio, rate), clip in zip(prompt["multi_modal_data"]["audio"], clips[1:])
    ] == [True] * 5
    assert tokenizer.kwargs["enable_thinking"]
    assert tokenizer.kwargs["add_generation_prompt"]


def test_thinker_continues_inside_reasoning_block(builder):
    prompts, tokenizer = builder
    prompt = prompts.thinker(UserTurn(text="Question"), (), reasoning_prefix="Thought prefix ")
    assert "multi_modal_data" not in prompt
    assert tokenizer.messages[-1] == {"role": "assistant", "reasoning": "Thought prefix ", "content": ""}
    assert tokenizer.kwargs["prefill_think"]
    assert tokenizer.kwargs["enable_thinking"]
    assert not tokenizer.kwargs["add_generation_prompt"]


@pytest.mark.parametrize(
    ("thought", "finished", "expected"),
    [
        ("", False, "[think-level: 1]"),
        ("In progress", False, "[think-level: 1]\nIn progress …"),
        ("Done", True, "[think-level: 1]\nDone"),
    ],
)
def test_speaker_prefills_latest_thought_and_spoken_prefix(builder, thought, finished, expected):
    prompts, tokenizer = builder
    prompts.speaker(
        UserTurn(np.zeros(320, dtype=np.float32), "And this"),
        (),
        instructions="Instructions",
        thought=thought,
        thought_finished=finished,
        spoken=" First clause, ",
    )
    assert tokenizer.messages == [
        {"role": "system", "content": "Instructions"},
        {"role": "user", "content": "<|audio|>\nAnd this"},
        {"role": "assistant", "reasoning": expected, "content": " First clause, "},
    ]
    assert tokenizer.kwargs["prefill_last"]
    assert not tokenizer.kwargs["enable_thinking"]
    assert not tokenizer.kwargs["add_generation_prompt"]


def test_unmatched_audio_placeholder_is_rejected(builder):
    prompts, _ = builder
    with pytest.raises(ValueError, match="one placeholder"):
        prompts.thinker(UserTurn(text="<|audio|>"), ())


def test_thinker_passes_tools_to_the_chat_template(builder):
    prompts, tokenizer = builder
    tools = [{"type": "function", "name": "get_weather"}]
    prompts.thinker(UserTurn(text="Weather?"), (), identity="Identity", tools=tools)
    assert tokenizer.kwargs["tools"] == tools


def test_thinker_appends_tool_guide_when_tools_are_declared(builder):
    prompts, tokenizer = builder
    tools = [{"type": "function", "name": "get_weather"}]
    prompts.thinker(UserTurn(text="Weather?"), (), identity="Identity", tools=tools)
    # thinker() appends GUIDE (tool-use rules) + TGUIDE["zh"] (operational hint)
    # when tools are declared; default language is "zh".
    assert tokenizer.messages[0] == {
        "role": "system",
        "content": "Identity" + GUIDE + TGUIDE["zh"],
    }


def test_thinker_leaves_identity_alone_without_tools(builder):
    prompts, tokenizer = builder
    prompts.thinker(UserTurn(text="Weather?"), (), identity="Identity")
    assert tokenizer.messages[0] == {"role": "system", "content": "Identity"}


def test_thinker_omits_tools_when_none_are_declared(builder):
    prompts, tokenizer = builder
    prompts.thinker(UserTurn(text="Weather?"), (), identity="Identity")
    assert "tools" not in tokenizer.kwargs


def test_thinker_carry_follows_the_user_message(builder):
    prompts, tokenizer = builder
    carry = [
        {"role": "assistant", "content": "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"},
        {"role": "tool", "content": "sunny"},
    ]
    prompts.thinker(UserTurn(text="Weather?"), (), carry=carry)
    assert tokenizer.messages[-3:] == [
        {"role": "user", "content": "Weather?"},
        *carry,
    ]


def test_history_renders_tool_messages_before_the_assistant_text(builder):
    prompts, tokenizer = builder
    turn = SpokenTurn(
        UserTurn(text="Weather?"),
        "It is sunny.",
        (ToolMessage("<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", "sunny"),),
    )
    prompts.thinker(UserTurn(text="Next"), (turn,))
    assert tokenizer.messages == [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"},
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
        {"role": "user", "content": "Next"},
    ]
