# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact incremental CustomVoice conditioning for one synthesis request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.inputs import tokens_input

from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)

if TYPE_CHECKING:
    from vllm.inputs import TokensPrompt

    from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerConfig
    from vllm_omni.model_executor.models.qwen3_tts.streaming_tokenizer import Qwen3TTSStreamingTokenizerSpec


@dataclass(frozen=True, slots=True)
class TalkerTextAppend:
    token_ids: list[int]
    final: bool


class SophonTalkerInput:
    """One encoder per request; serialize push calls on the owning session.

    A prefix without stable body tokens does not open a worker request. The
    first update with stable body tokens is a prompt; later updates are token
    deltas. EOF flushes the encoder even if no text arrives with it.
    """

    def __init__(
        self,
        spec: Qwen3TTSStreamingTokenizerSpec,
        config: Qwen3TTSTalkerConfig,
        *,
        voice: str,
        max_model_len: int,
    ) -> None:
        voice = voice.strip().lower()
        if voice not in config.spk_id:
            raise ValueError(f"Unknown Sophon Talker voice: {voice!r}")
        self._voice = voice
        self._config = config
        self._max_model_len = max_model_len
        self._encoder = spec.create_stream()
        self._prefill_ids = self._encoder.feed("<|im_start|>assistant\n", final=False)
        self._text = ""
        self._started = self._closed = False

    def new_segment(self) -> SophonTalkerInput:
        """Start fresh text state without changing the reply's voice or model limits."""
        return SophonTalkerInput(self._encoder.spec, self._config, voice=self._voice, max_model_len=self._max_model_len)

    def push(self, text: str, *, final: bool = False) -> TokensPrompt | TalkerTextAppend | None:
        if self._closed:
            raise RuntimeError("Sophon Talker text input has already ended")
        self._closed = final
        tokens = self._encoder.feed(text, final=final)
        if self._started:
            return TalkerTextAppend(tokens, final) if tokens or final else None
        self._text += text
        self._prefill_ids.extend(tokens)
        spec = self._encoder.spec
        body = self._prefill_ids[len(spec.header_ids) :]
        if not self._text.strip() or not body:
            if final and self._text.strip():
                raise ValueError("Sophon Talker text has no body tokens at EOF")
            return None

        assistant_ids = self._prefill_ids + spec.footer_ids
        params = {
            "task_type": ["CustomVoice"],
            "text": [self._text],
            "speaker": [self._voice],
            "language": ["Auto"],
            "instruct": [""],
            "non_streaming_mode": [False],
            "input_stream": {"token_ids": body, "final": final},
            PRECOMPUTED_TEXT_IDS_KEY: [assistant_ids],
        }
        # Built-in CustomVoice has no instruction rows; the only lookup in
        # the shared estimator is the assistant sequence already encoded above.
        length = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            params,
            task_type="CustomVoice",
            tokenize_prompt=lambda _: assistant_ids,
            codec_language_id=self._config.codec_language_id,
            spk_is_dialect=self._config.spk_is_dialect,
        )
        if length >= self._max_model_len:
            raise ValueError("Sophon Talker prompt leaves no room for generation")
        prompt = tokens_input(prompt_token_ids=[1] * length)
        prompt["additional_information"] = params
        self._text = ""
        self._prefill_ids.clear()
        self._started = True
        return prompt
