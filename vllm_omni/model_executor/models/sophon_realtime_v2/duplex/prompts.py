# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Render Sophon v2's audio-only DuplexJev requests with the cowork template."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .turn import TurnQuestion

if TYPE_CHECKING:
    import numpy as np
    from transformers import PreTrainedTokenizerBase
    from vllm.inputs import TextPrompt

_AUDIO_TOKEN = "<|audio|>"
_AUDIO_RATE = 16000
HISTORY_TURNS = 4


@dataclass(frozen=True, slots=True)
class UserTurn:
    """One owned snapshot. Audio is decoded 16 kHz mono float PCM."""

    audio: np.ndarray | None = None
    text: str = ""


@dataclass(frozen=True, slots=True)
class ToolMessage:
    """One tool call + result pair in a spoken turn's history.

    ``call_xml`` is the assistant's ``<tool_call>`` block; ``result`` is the
    text the tool returned (rendered as a ``role: "tool"`` message).
    """

    call_xml: str
    result: str


import re as _re

_FN_NAME_RE = _re.compile(r"<function=([^>\s]+)>")
_FN_ARGS_RE = _re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", _re.DOTALL)


def _extract_function_name(call_xml: str) -> str:
    m = _FN_NAME_RE.search(call_xml)
    return m.group(1).strip() if m else ""


def _extract_function_arguments(call_xml: str) -> dict[str, object]:
    args: dict[str, object] = {}
    for key, value in _FN_ARGS_RE.findall(call_xml):
        value = value.strip()
        try:
            import json as _json
            args[key] = _json.loads(value)
        except Exception:
            args[key] = value
    return args


@dataclass(frozen=True)
class SpokenTurn:
    user: UserTurn
    assistant: str
    tool_messages: tuple[ToolMessage, ...] = field(default_factory=tuple)


class SophonPromptBuilder:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, cowork_template: str) -> None:
        self._tokenizer = tokenizer
        self._template = cowork_template
        self._audio_token_id = tokenizer.convert_tokens_to_ids(_AUDIO_TOKEN)
        if self._audio_token_id in (None, tokenizer.unk_token_id):
            raise ValueError("DuplexJev tokenizer is missing the audio placeholder")

    def turn_check(self, question: TurnQuestion, audio: np.ndarray) -> TextPrompt:
        return self._render([{"role": "user", "content": question.prompt}], [audio], enable_thinking=False)

    def thinker(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        identity: str = "",
        reasoning_prefix: str | None = None,
        tools: list[object] | None = None,
        carry: list[dict[str, object]] | None = None,
    ) -> TextPrompt:
        messages, audio = self._conversation(user, history, identity)
        if carry:
            messages.extend(carry)
        if reasoning_prefix is not None:
            messages.append({"role": "assistant", "reasoning": reasoning_prefix, "content": ""})
        return self._render(messages, audio, enable_thinking=True, prefill_think=reasoning_prefix is not None, tools=tools)

    def speaker(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        instructions: str = "",
        thought: str,
        thought_finished: bool,
        spoken: str,
    ) -> TextPrompt:
        messages, audio = self._conversation(user, history, instructions)
        reasoning = "[think-level: 1]"
        if thought:
            reasoning += "\n" + thought + ("" if thought_finished else " …")
        messages.append({"role": "assistant", "reasoning": reasoning, "content": spoken})
        return self._render(messages, audio, enable_thinking=False, prefill_last=True)

    @staticmethod
    def _conversation(
        user: UserTurn, history: Sequence[SpokenTurn], system_prompt: str
    ) -> tuple[list[dict[str, object]], list[np.ndarray]]:
        messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt}] if system_prompt else []
        audio: list[np.ndarray] = []

        def append_user(turn: UserTurn) -> None:
            parts = []
            if turn.audio is not None:
                parts.append(_AUDIO_TOKEN)
                audio.append(turn.audio)
            if turn.text:
                parts.append(turn.text)
            if not parts:
                raise ValueError("Sophon user turn has neither audio nor text")
            messages.append({"role": "user", "content": "\n".join(parts)})

        for turn in history[-HISTORY_TURNS:]:
            append_user(turn.user)
            # Render tool call/result pairs interleaved in assistant message.
            if turn.tool_messages:
                # First tool call is part of the assistant's reply; subsequent
                # ones appear as separate assistant turns after each tool result.
                first = turn.tool_messages[0]
                messages.append({
                    "role": "assistant",
                    "content": turn.assistant,
                    "tool_calls": [{"type": "function", "function": {
                        "name": _extract_function_name(first.call_xml),
                        "arguments": _extract_function_arguments(first.call_xml),
                    }}],
                })
                messages.append({"role": "tool", "content": first.result})
                for tm in turn.tool_messages[1:]:
                    messages.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"type": "function", "function": {
                            "name": _extract_function_name(tm.call_xml),
                            "arguments": _extract_function_arguments(tm.call_xml),
                        }}],
                    })
                    messages.append({"role": "tool", "content": tm.result})
                # Final assistant text (what was actually spoken)
                if turn.assistant:
                    messages.append({"role": "assistant", "content": turn.assistant})
            else:
                messages.append({"role": "assistant", "content": turn.assistant})
        append_user(user)
        return messages, audio

    def _render(
        self,
        messages: list[dict[str, object]],
        audio: list[np.ndarray],
        *,
        enable_thinking: bool,
        prefill_last: bool = False,
        prefill_think: bool = False,
        tools: list[object] | None = None,
    ) -> TextPrompt:
        kwargs: dict[str, object] = {
            "chat_template": self._template,
            "tokenize": False,
            "add_generation_prompt": not (prefill_last or prefill_think),
            "enable_thinking": enable_thinking,
            "prefill_last": prefill_last,
            "prefill_think": prefill_think,
        }
        if tools:
            kwargs["tools"] = tools
        rendered = self._tokenizer.apply_chat_template(messages, **kwargs)
        if rendered.count(_AUDIO_TOKEN) != len(audio):
            raise ValueError("Sophon prompt must contain one placeholder for each audio snapshot")
        # A token-ID dict takes the DuplexStagePort fast path and skips audio
        # preprocessing. Supply text so the renderer expands each placeholder.
        prompt: TextPrompt = {"prompt": rendered}
        if audio:
            prompt["multi_modal_data"] = {"audio": [(samples, _AUDIO_RATE) for samples in audio]}
        return prompt
