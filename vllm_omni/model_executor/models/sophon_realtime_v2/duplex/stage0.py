# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private DuplexJev requests used by Sophon's duplex controller."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

import regex
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

from .tool_calls import TOOL_BUDGET, TOOL_ROUNDS, parse_calls
from .turn import TURN_TOP_LOGPROBS

if TYPE_CHECKING:
    import numpy as np
    from vllm.outputs import CompletionOutput, RequestOutput

    from vllm_omni.engine.duplex.session.private_stages import SessionPrivateStages

    from .prompts import SophonPromptBuilder, SpokenTurn, UserTurn
    from .turn import TurnQuestion

_THOUGHT_OPEN = "<think>"
_THOUGHT_END = "</think>"
_BUDGET_SUFFIX = "\n\nI have used up my reasoning budget, so I commit to the most likely answer now. The answer is:"
_CLAUSE_END = regex.compile(r"[，。！？；!?;\n]|[,.](?=\s)")


def _build_call_xml(tool_result: dict[str, object]) -> str:
    """Reconstruct the assistant <tool_call> block from a settled tool result."""
    name = str(tool_result.get("name", ""))
    try:
        args: dict[str, object] = json.loads(str(tool_result.get("arguments", "{}")))
    except Exception:
        args = {}
    params = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
        for k, v in args.items()
    )
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"
_HAN = regex.compile(r"[一-鿿]")


def _completion(output: RequestOutput) -> CompletionOutput:
    if len(output.outputs) != 1:
        raise RuntimeError("Sophon Stage 0 needs exactly one completion")
    return output.outputs[0]


def _thought_text(text: str, *, closed: bool) -> str:
    if not closed:
        # Do not pass a marker fragment to the next Speaker prompt.
        for marker in (_THOUGHT_END, _THOUGHT_OPEN):
            for length in range(len(marker) - 1, 0, -1):
                if text.endswith(marker[:length]):
                    text = text[:-length]
                    break
    return text.replace(_THOUGHT_OPEN, "").strip()


def _clause_end(text: str, *, filler: bool = False) -> int | None:
    stripped = text.lstrip()
    if len(stripped.rstrip()) < 2:
        return None
    for match in _CLAUSE_END.finditer(text, len(text) - len(stripped) + 1):
        prefix = text[: match.end()]
        if filler or len(prefix.split()) >= 6 or (len(prefix.strip()) >= 12 and _HAN.search(prefix)):
            return match.end()
    return None


@dataclass(frozen=True, slots=True)
class SpeakerClause:
    text: str
    eos: bool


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

    async def think(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        identity: str,
        on_thought: Callable[[str, bool], None],
        timeout_s: float,
        language: str = "zh",
    ) -> None:
        """Publish private thought snapshots, never post-reasoning answer text."""
        raw = ""
        thought = ""
        closed = False

        def collect(output: RequestOutput) -> bool:
            nonlocal raw, thought, closed
            raw += _completion(output).text
            prefix, marker, _ = raw.partition(_THOUGHT_END)
            closed = bool(marker)
            latest = _thought_text(prefix, closed=closed)
            if latest != thought or closed:
                thought = latest
                on_thought(thought, closed)
            return closed

        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.thinker(user, history, identity=identity, language=language),
            sampling_params=SamplingParams(temperature=0, max_tokens=1600, output_kind=RequestOutputKind.DELTA),
            timeout_s=timeout_s,
            on_output=collect,
        )
        if closed:
            return
        conclusion = ""

        def collect_conclusion(output: RequestOutput) -> bool:
            nonlocal conclusion
            conclusion = _completion(output).text.strip()
            return False

        prefix = thought + _BUDGET_SUFFIX
        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.thinker(user, history, identity=identity, reasoning_prefix=prefix, language=language),
            sampling_params=SamplingParams(
                temperature=0, max_tokens=24, stop=["\n", _THOUGHT_END], output_kind=RequestOutputKind.FINAL_ONLY
            ),
            timeout_s=timeout_s,
            on_output=collect_conclusion,
        )
        on_thought(prefix + " " + (conclusion or "unknown"), True)

    async def think_with_tools(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        identity: str,
        tools: list[object],
        on_thought: Callable[[str, bool], None],
        timeout_s: float,
        carry: list[dict[str, object]] | None = None,
        base_thought: str = "",
        on_thought_closed: Callable[[], None] | None = None,
        language: str = "zh",
    ) -> dict[str, object] | None:
        """Thinker in tool mode: parse <tool_call> blocks; return first call or None.

        ``carry`` holds the assistant/tool messages of earlier tool rounds in
        this turn (the official gateway's ``carry``), and ``base_thought`` the
        ``[called name(args) -> result]`` summary those rounds contribute to the
        thought text. The return value is a dict ``{"call_id", "name",
        "arguments"}`` when a tool call was detected, or ``None`` when the model
        answered directly (caller reads thought text via ``on_thought``).

        ``on_thought_closed`` is called exactly once, on the event-loop thread,
        immediately when ``</think>`` closes.  The caller can use this to start a
        concurrent Speaker filler request while the Thinker stream continues
        generating the ``<tool_call>`` block.  The callback must not block.
        """
        carry = list(carry or [])

        def emit(text: str, done: bool) -> None:
            combined = (base_thought + "\n" + text).strip() if base_thought else text
            on_thought(combined, done)

        raw = ""
        thought = ""
        closed = False
        closed_emitted = False
        thought_closed_fired = False

        def collect(output: RequestOutput) -> bool:
            # Tool mode must read past ``</think>``: the tool call is written in
            # the content that follows it, so the stream is never stopped early.
            nonlocal raw, thought, closed, closed_emitted, thought_closed_fired
            raw += _completion(output).text
            prefix, marker, _ = raw.partition(_THOUGHT_END)
            closed = bool(marker)
            latest = _thought_text(prefix, closed=closed)
            if latest != thought or (closed and not closed_emitted):
                thought = latest
                closed_emitted = closed_emitted or closed
                emit(thought, closed)
                # Notify the caller as soon as </think> closes so it can start
                # a concurrent Speaker filler without waiting for the full
                # <tool_call> block.  Fire exactly once.
                if closed and not thought_closed_fired and on_thought_closed is not None:
                    thought_closed_fired = True
                    on_thought_closed()
            return False

        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.thinker(user, history, identity=identity, tools=tools, carry=carry),
            sampling_params=SamplingParams(
                temperature=0, max_tokens=TOOL_BUDGET, output_kind=RequestOutputKind.DELTA
            ),
            timeout_s=timeout_s,
            on_output=collect,
        )

        # A closed think block followed by content may carry a tool call.
        if closed:
            _, _, content = raw.partition(_THOUGHT_END)
            calls = parse_calls(content)
            if calls:
                call = calls[0]
                return {
                    "call_id": f"call_{uuid.uuid4().hex[:12]}",
                    "name": str(call.get("name", "")),
                    "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
                }
            return None

        # The think block never closed within the budget: force a short
        # conclusion, exactly like the non-tool path, and answer from it.
        conclusion = ""

        def collect_conclusion(output: RequestOutput) -> bool:
            nonlocal conclusion
            conclusion = _completion(output).text.strip()
            return False

        prefix = thought + _BUDGET_SUFFIX
        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.thinker(
                user, history, identity=identity, tools=tools, carry=carry,
                reasoning_prefix=prefix, language=language,
            ),
            sampling_params=SamplingParams(
                temperature=0, max_tokens=24, stop=["\n", _THOUGHT_END],
                output_kind=RequestOutputKind.FINAL_ONLY,
            ),
            timeout_s=timeout_s,
            on_output=collect_conclusion,
        )
        emit(prefix + " " + (conclusion or "unknown"), True)
        return None

    async def speak_clause(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        instructions: str,
        thought: str,
        thought_finished: bool,
        spoken: str,
        on_text: Callable[[str], None],
        timeout_s: float,
        filler: bool = False,
    ) -> SpeakerClause:
        """Stream private clause snapshots; only the controller can release them."""
        raw = ""
        current = ""
        eos = False

        def collect(output: RequestOutput) -> bool:
            nonlocal raw, current, eos
            completion = _completion(output)
            raw += completion.text
            end = _clause_end(raw, filler=filler)
            candidate = raw[:end]
            eos = completion.finish_reason == "stop" and (end is None or end == len(raw))
            if candidate != current:
                current = candidate
                on_text(current)
            return end is not None

        await self._stages.start(
            stage_id=0,
            prompt=self._prompts.speaker(
                user,
                history,
                instructions=instructions,
                thought=thought,
                thought_finished=thought_finished,
                spoken=spoken,
            ),
            sampling_params=SamplingParams(
                temperature=0, max_tokens=30 if filler else 60, output_kind=RequestOutputKind.DELTA
            ),
            timeout_s=timeout_s,
            on_output=collect,
        )
        return SpeakerClause(current, eos)
