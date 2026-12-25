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
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.prompts import SophonPromptBuilder
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.stage0 import SophonStage0
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import turn_question

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _output(candidates):
    return RequestOutput(
        request_id="test",
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0, text="D", token_ids=[1], cumulative_logprob=None, logprobs=candidates, finish_reason="length"
            )
        ],
        finished=True,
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
