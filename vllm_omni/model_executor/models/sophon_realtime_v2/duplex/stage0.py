# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private DuplexJev requests used by Sophon's duplex controller."""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING

from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

from .turn import TURN_TOP_LOGPROBS

if TYPE_CHECKING:
    import numpy as np
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.session.private_stages import SessionPrivateStages

    from .prompts import SophonPromptBuilder
    from .turn import TurnQuestion


class SophonStage0:
    def __init__(self, stages: SessionPrivateStages, prompts: SophonPromptBuilder) -> None:
        self._stages = stages
        self._prompts = prompts

    async def classify(self, question: TurnQuestion, audio: np.ndarray, *, timeout_s: float) -> tuple[float, float]:
        """Return (finished, backchannel) from the exact first-token candidate list."""
        probabilities: tuple[float, float] | None = None

        def collect(output: RequestOutput) -> bool:
            nonlocal probabilities
            if not output.finished:
                return False
            if len(output.outputs) != 1:
                raise RuntimeError("Sophon turn check needs exactly one completion")
            completion = output.outputs[0]
            if len(completion.token_ids) != 1 or not completion.logprobs or len(completion.logprobs) != 1:
                raise RuntimeError("Sophon turn check produced no single-token logprobs")
            top = []
            for logprob in islice(completion.logprobs[0].values(), TURN_TOP_LOGPROBS):
                if logprob.decoded_token is None:
                    raise RuntimeError("Sophon turn check needs detokenized logprobs")
                # The reference consumes Chat Completions, which floors scores
                # at -9999 before returning the ordered candidate list.
                top.append((logprob.decoded_token, max(logprob.logprob, -9999.0)))
            if not top:
                raise RuntimeError("Sophon turn check produced an empty candidate list")
            probabilities = question.probabilities(top)
            return False

        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.turn_check(question, audio),
            sampling_params=SamplingParams(
                temperature=0,
                max_tokens=1,
                logprobs=TURN_TOP_LOGPROBS,
                output_kind=RequestOutputKind.FINAL_ONLY,
            ),
            timeout_s=timeout_s,
            on_output=collect,
        )
        if probabilities is None:
            raise RuntimeError("Sophon turn check completed without a result")
        return probabilities
