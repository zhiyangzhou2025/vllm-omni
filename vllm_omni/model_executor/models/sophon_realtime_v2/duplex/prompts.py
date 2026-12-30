# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Render Sophon v2's audio-only DuplexJev requests with the cowork template."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .tool_calls import GUIDE, TGUIDE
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
    # Latest image for this turn: a data URL ("data:image/jpeg;base64,...") or
    # a plain base64 JPEG/PNG string.  None means audio/text only.
    image: str | None = None


@dataclass(frozen=True, slots=True)
class ToolMessage:
    """One tool call + result pair in a spoken turn's history.

    ``call_xml`` is the assistant's ``<tool_call>`` block (raw model content);
    ``result`` is the text the tool returned (rendered as a ``role: "tool"``
    message).
    """

    call_xml: str
    result: str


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
        return self._render([{"role": "user", "content": question.prompt}], [audio], [], enable_thinking=False)

    def thinker(
        self,
        user: UserTurn,
        history: Sequence[SpokenTurn],
        *,
        identity: str = "",
        reasoning_prefix: str | None = None,
        tools: list[object] | None = None,
        carry: list[dict[str, object]] | None = None,
        language: str = "zh",
    ) -> TextPrompt:
        # Mirror the official gateway (gateway.py:200–207, 445): when tools are
        # declared, append the tool-use guide (GUIDE) and the per-language
        # operational hint (TGUIDE) telling the thinker not to write a lead-in.
        if tools and identity:
            effective_identity = identity + GUIDE + TGUIDE.get(language, TGUIDE["en"])
        else:
            effective_identity = identity
        messages, audio, images = self._conversation(user, history, effective_identity)
        if carry:
            messages.extend(carry)
        if reasoning_prefix is not None:
            messages.append({"role": "assistant", "reasoning": reasoning_prefix, "content": ""})
        return self._render(messages, audio, images, enable_thinking=True, prefill_think=reasoning_prefix is not None, tools=tools)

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
        # Mirror gateway.py:392 hist_msgs(hist, tools=False): the speaker must
        # not see raw <tool_call> markup from history turns or it may copy it
        # into speech.
        messages, audio, images = self._conversation(user, history, instructions,
                                                     include_tool_history=False)
        reasoning = "[think-level: 1]"
        if thought:
            reasoning += "\n" + thought + ("" if thought_finished else " …")
        messages.append({"role": "assistant", "reasoning": reasoning, "content": spoken})
        return self._render(messages, audio, images, enable_thinking=False, prefill_last=True)

    @staticmethod
    def _conversation(
        user: UserTurn,
        history: Sequence[SpokenTurn],
        system_prompt: str,
        *,
        include_tool_history: bool = True,
    ) -> tuple[list[dict[str, object]], list[np.ndarray], list[str]]:
        messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt}] if system_prompt else []
        audio: list[np.ndarray] = []
        images: list[str] = []

        def append_user(turn: UserTurn, *, with_image: bool) -> None:
            # Mirror the official gateway: UC() rides the newest picture with the
            # current user content (gateway.py:188-191), while history turns go
            # through UCH(), which strips the picture away (gateway.py:139-141).
            url = None
            if with_image and turn.image is not None:
                url = turn.image if turn.image.startswith("data:image/") else (
                    "data:image/jpeg;base64," + turn.image
                )
                images.append(url)
            parts: list[object] = []
            if url is not None:
                parts.append({"type": "image_url", "image_url": {"url": url}})
            if turn.audio is not None:
                parts.append(_AUDIO_TOKEN)
                audio.append(turn.audio)
            if turn.text:
                parts.append(turn.text)
            if not parts:
                raise ValueError("Sophon user turn has neither audio, text, nor image")
            if url is None:
                messages.append({"role": "user", "content": "\n".join(str(p) for p in parts)})
            else:
                # With an image the content must be a part list so vLLM routes
                # the image_url to the vision tower; plain strings are wrapped
                # as text parts.
                content: list[dict[str, object]] = []
                for p in parts:
                    if isinstance(p, str):
                        content.append({"type": "text", "text": p})
                    else:
                        content.append(p)  # type: ignore[arg-type]
                messages.append({"role": "user", "content": content})

        for turn in history[-HISTORY_TURNS:]:
            append_user(turn.user, with_image=False)
            # Mirror the official gateway's hist_msgs order: the raw tool-call
            # messages precede the assistant's final spoken text.
            # include_tool_history=False mirrors hist_msgs(hist, tools=False):
            # the Speaker must not see <tool_call> markup or it may copy it into
            # speech (gateway.py:390-392 comment).
            if include_tool_history:
                for tm in turn.tool_messages:
                    messages.append({"role": "assistant", "content": tm.call_xml})
                    messages.append({"role": "tool", "content": tm.result})
            messages.append({"role": "assistant", "content": turn.assistant})
        append_user(user, with_image=True)
        return messages, audio, images

    def _render(
        self,
        messages: list[dict[str, object]],
        audio: list[np.ndarray],
        images: list[str],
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
        mm_data: dict[str, object] = {}
        if audio:
            mm_data["audio"] = [(samples, _AUDIO_RATE) for samples in audio]
        if images:
            mm_data["image"] = images
        if mm_data:
            prompt["multi_modal_data"] = mm_data
        return prompt
