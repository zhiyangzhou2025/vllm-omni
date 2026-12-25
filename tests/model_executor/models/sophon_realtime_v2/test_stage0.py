# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from math import log

import numpy as np
import pytest
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import RequestOutputKind

from tests.model_executor.models.sophon_realtime_v2.test_prompts import _Tokenizer
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.prompts import SophonPromptBuilder, UserTurn
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.stage0 import SophonStage0, SpeakerClause
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import turn_question

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _output(candidates=None, *, text="D", finish_reason="length"):
    return RequestOutput(
        request_id="test",
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=[1],
                cumulative_logprob=None,
                logprobs=candidates,
                finish_reason=finish_reason,
            )
        ],
        finished=finish_reason is not None,
    )


class _Stages:
    def __init__(self, output):
        self.output = output

    def start(self, *, on_output, **kwargs):
        self.request = kwargs

        async def run():
            assert on_output(self.output) is False

        return asyncio.create_task(run())


async def test_classify_requests_one_token_and_uses_first_twenty_candidates():
    # Chinese D=finished, C=backchannel. The late, higher-scored D is outside
    # Chat Completions' top-20 slice. The lower-scored duplicate C is ignored.
    top = {
        1: Logprob(log(0.6), decoded_token=" D"),
        2: Logprob(log(0.3), decoded_token="\nC"),
        3: Logprob(log(0.06), decoded_token="A"),
        4: Logprob(log(0.04), decoded_token="B"),
        5: Logprob(log(0.01), decoded_token=" C "),
        **{i: Logprob(-20, decoded_token="other") for i in range(6, 21)},
        21: Logprob(0, decoded_token="D"),
    }
    stages = _Stages(_output([top]))
    tokenizer = _Tokenizer()
    classifier = SophonStage0(stages, SophonPromptBuilder(tokenizer, "cowork template"))
    audio = np.zeros(320, dtype=np.float32)
    question = turn_question("zh", "Previous sentence.")
    assert await classifier.classify(question, audio, timeout_s=0.25) == pytest.approx((0.6, 0.3))
    request = stages.request
    assert request["stage_id"] == 0
    assert request["timeout_s"] == 0.25
    params = request["sampling_params"]
    assert (params.temperature, params.max_tokens, params.logprobs) == (0, 1, 20)
    assert params.output_kind == RequestOutputKind.FINAL_ONLY and params.detokenize
    assert request["prompt"]["prompt"] == question.prompt
    [(samples, rate)] = request["prompt"]["multi_modal_data"]["audio"]
    assert samples is audio and rate == 16000
    assert not tokenizer.kwargs["enable_thinking"]


async def test_classify_matches_chat_logprob_floor():
    candidates = [{1: Logprob(-10000, decoded_token="D"), 2: Logprob(-11000, decoded_token="C")}]
    classifier = SophonStage0(_Stages(_output(candidates)), SophonPromptBuilder(_Tokenizer(), "cowork template"))
    assert await classifier.classify(turn_question(), np.zeros(320, dtype=np.float32), timeout_s=1) == (0.5, 0.5)


@pytest.mark.parametrize(
    "candidates,error",
    [
        (None, "no single-token logprobs"),
        ([{}], "empty candidate list"),
        ([{1: Logprob(-0.4)}], "needs detokenized logprobs"),
    ],
)
async def test_classify_rejects_missing_or_undecoded_logprobs(candidates, error):
    classifier = SophonStage0(_Stages(_output(candidates)), SophonPromptBuilder(_Tokenizer(), "cowork template"))
    with pytest.raises(RuntimeError, match=error):
        await classifier.classify(turn_question(), np.zeros(320, dtype=np.float32), timeout_s=1)


class _Streams:
    def __init__(self, tokenizer, *streams):
        self.tokenizer = tokenizer
        self.streams = iter(streams)
        self.requests = []
        self.stopped = []

    def start(self, *, on_output, **kwargs):
        self.requests.append((self.tokenizer.messages, self.tokenizer.kwargs, kwargs))
        stream = next(self.streams)

        async def run():
            for output in stream:
                if on_output(output):
                    self.stopped.append(output.outputs[0].text)
                    return
                if output.finished:
                    return
            pytest.fail("Fake stage stream did not finish")

        return asyncio.create_task(run())


async def test_filler_uses_short_budget_and_first_punctuation():
    tokenizer = _Tokenizer()
    stages = _Streams(tokenizer, [_output(text=" check! Extra")])
    stage = SophonStage0(stages, SophonPromptBuilder(tokenizer, "cowork template"))
    clause = await stage.speak_clause(
        UserTurn(text="Question"),
        (),
        instructions="",
        thought="",
        thought_finished=False,
        spoken=" Let me",
        on_text=lambda draft: None,
        timeout_s=2,
        filler=True,
    )
    assert clause == SpeakerClause(" check!", False)
    [(messages, _, request)] = stages.requests
    assert messages[-1]["content"] == " Let me"
    assert request["sampling_params"].max_tokens == 30


async def test_thinker_keeps_answer_and_split_markers_out_of_thought():
    tokenizer = _Tokenizer()
    stages = _Streams(
        tokenizer,
        [
            _output(text="<thi", finish_reason=None),
            _output(text="nk> First", finish_reason=None),
            _output(text=" fact </th", finish_reason=None),
            _output(text="ink>Never share this answer", finish_reason=None),
        ],
    )
    stage = SophonStage0(stages, SophonPromptBuilder(tokenizer, "cowork template"))
    seen = []
    await stage.think(
        UserTurn(text="Question"), (), identity="Identity", on_thought=lambda *x: seen.append(x), timeout_s=2
    )
    assert seen == [("First", False), ("First fact", False), ("First fact", True)]
    assert len(stages.stopped) == 1
    [(messages, template, request)] = stages.requests
    assert messages[0] == {"role": "system", "content": "Identity"}
    assert template["enable_thinking"]
    params = request["sampling_params"]
    assert (params.temperature, params.max_tokens, params.output_kind) == (0, 1600, RequestOutputKind.DELTA)


async def test_thinker_without_close_prefills_short_conclusion():
    tokenizer = _Tokenizer()
    stages = _Streams(tokenizer, [_output(text="<think> Some thought")], [_output(text=" the conclusion ")])
    stage = SophonStage0(stages, SophonPromptBuilder(tokenizer, "cowork template"))
    seen = []
    await stage.think(UserTurn(text="Question"), (), identity="", on_thought=lambda *x: seen.append(x), timeout_s=2)
    assert seen[0] == ("Some thought", False)
    _, (messages, template, request) = stages.requests
    prefix = messages[-1]["reasoning"]
    assert prefix.startswith("Some thought\n\nI have used up my reasoning budget")
    assert template["prefill_think"] and not template["add_generation_prompt"]
    params = request["sampling_params"]
    assert (params.max_tokens, params.output_kind, params.stop) == (
        24,
        RequestOutputKind.FINAL_ONLY,
        ["\n", "</think>"],
    )
    assert seen[-1] == (prefix + " the conclusion", True)


@pytest.mark.parametrize(
    "deltas,text,eos",
    [
        (
            [(" 值是 81.8，仍然太短", None), ("而且补充足够信息。多余文字", "stop")],
            " 值是 81.8，仍然太短而且补充足够信息。",
            False,
        ),
        (
            [("The result equals exactly 81.8 units.", None), (" Follow-up", "stop")],
            "The result equals exactly 81.8 units.",
            False,
        ),
        ([("Done.", "stop")], "Done.", True),
    ],
)
async def test_speaker_clause_uses_current_thought_and_prefix(deltas, text, eos):
    tokenizer = _Tokenizer()
    stages = _Streams(tokenizer, [_output(text=delta, finish_reason=reason) for delta, reason in deltas])
    stage = SophonStage0(stages, SophonPromptBuilder(tokenizer, "cowork template"))
    seen = []
    clause = await stage.speak_clause(
        UserTurn(text="Question"),
        (),
        instructions="Instructions",
        thought="New thought",
        thought_finished=False,
        spoken="Earlier reply.",
        on_text=seen.append,
        timeout_s=2,
    )
    assert clause == SpeakerClause(text, eos)
    assert seen[-1] == text
    [(messages, template, request)] = stages.requests
    assert messages[-1] == {
        "role": "assistant",
        "reasoning": "[think-level: 1]\nNew thought …",
        "content": "Earlier reply.",
    }
    assert template["prefill_last"] and not template["enable_thinking"]
    params = request["sampling_params"]
    assert (params.temperature, params.max_tokens, params.output_kind) == (0, 60, RequestOutputKind.DELTA)
