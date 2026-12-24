# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Render Sophon v2's audio-only DuplexJev requests with the cowork template."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .turn import TurnQuestion

if TYPE_CHECKING:
    import numpy as np
    from transformers import PreTrainedTokenizerBase
    from vllm.inputs import TextPrompt

_AUDIO_TOKEN = "<|audio|>"
_AUDIO_RATE = 16000
_HISTORY_TURNS = 4


@dataclass(frozen=True, slots=True)
class UserTurn:
    """One owned snapshot. Audio is decoded 16 kHz mono float PCM."""

    audio: np.ndarray | None = None
    text: str = ""


@dataclass(frozen=True, slots=True)
class SpokenTurn:
    user: UserTurn
    assistant: str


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
    ) -> TextPrompt:
        messages, audio = self._conversation(user, history, identity)
        if reasoning_prefix is not None:
            messages.append({"role": "assistant", "reasoning": reasoning_prefix, "content": ""})
        return self._render(messages, audio, enable_thinking=True, prefill_think=reasoning_prefix is not None)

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
    ) -> tuple[list[dict[str, str]], list[np.ndarray]]:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        audio = []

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

        for turn in history[-_HISTORY_TURNS:]:
            append_user(turn.user)
            messages.append({"role": "assistant", "content": turn.assistant})
        append_user(user)
        return messages, audio

    def _render(
        self,
        messages: list[dict[str, str]],
        audio: list[np.ndarray],
        *,
        enable_thinking: bool,
        prefill_last: bool = False,
        prefill_think: bool = False,
    ) -> TextPrompt:
        rendered = self._tokenizer.apply_chat_template(
            messages,
            chat_template=self._template,
            tokenize=False,
            add_generation_prompt=not (prefill_last or prefill_think),
            enable_thinking=enable_thinking,
            prefill_last=prefill_last,
            prefill_think=prefill_think,
        )
        if rendered.count(_AUDIO_TOKEN) != len(audio):
            raise ValueError("Sophon prompt must contain one placeholder for each audio snapshot")
        # A token-ID dict takes the DuplexStagePort fast path and skips audio
        # preprocessing. Supply text so the renderer expands each placeholder.
        prompt: TextPrompt = {"prompt": rendered}
        if audio:
            prompt["multi_modal_data"] = {"audio": [(samples, _AUDIO_RATE) for samples in audio]}
        return prompt
