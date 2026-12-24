# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve reference-conditioned CustomVoice requests on the Sophon pipeline."""

from dataclasses import dataclass

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import IncrementalTTSInput, PreparedRequest, conditioning_cache_salt
from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import Qwen3TTSAdapter, _ref_audio_wire_waveform
from vllm_omni.model_executor.models.sophon_tts_flash import MODEL_TYPE, REFERENCE_AUDIO_KEY, check_reference_duration


async def _attach_reference(adapter: Qwen3TTSAdapter, request: OpenAICreateSpeechRequest, prepared: PreparedRequest):
    if request.ref_audio is not None:
        if not isinstance(request.ref_audio, str):
            raise ValueError("Sophon-TTS-Flash requires a single reference audio clip")
        wav, sr, cache_key = await adapter.ctx.server._resolve_ref_audio_array(request.ref_audio)
        check_reference_duration(len(wav), sr)
        prepared.tts_params[REFERENCE_AUDIO_KEY] = [[_ref_audio_wire_waveform(wav), sr]]
        prepared.tts_params["ref_audio_cache_key"] = cache_key
        prepared.prompt["cache_salt"] = conditioning_cache_salt(request, prepared.tts_params)


@dataclass
class _SophonIncrementalInput:
    stream: IncrementalTTSInput
    adapter: Qwen3TTSAdapter
    request: OpenAICreateSpeechRequest

    async def build(self, text: str, *, final: bool) -> PreparedRequest:
        prepared = await self.stream.build(text, final=final)
        await _attach_reference(self.adapter, self.request, prepared)
        return prepared

    async def append(self, request_id: str, text: str, *, final: bool) -> None:
        await self.stream.append(request_id, text, final=final)


@register_tts_adapter
class SophonTTSFlashAdapter(Qwen3TTSAdapter):
    name = MODEL_TYPE
    stage_keys = frozenset({MODEL_TYPE})

    async def create_incremental_input(self, request: OpenAICreateSpeechRequest) -> IncrementalTTSInput:
        stream = await super().create_incremental_input(request)
        if request.ref_audio is None:
            return stream
        return _SophonIncrementalInput(stream, self, request)

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        if request.ref_audio is None or request.task_type not in (None, "CustomVoice"):
            return super().validate(request)
        if not isinstance(request.ref_audio, str):
            return "Sophon-TTS-Flash requires a single reference audio clip"
        if err := self.ctx.server._validate_ref_audio_format(request.ref_audio):
            return err
        if request.x_vector_only_mode is False:
            return "Sophon-TTS-Flash only supports x-vector voice cloning"
        normalized = request.model_copy(
            update={
                "task_type": "CustomVoice",
                "voice": request.voice or "chelsie",
                "ref_audio": None,
                "x_vector_only_mode": None,
            }
        )
        if err := super().validate(normalized):
            return err
        request.task_type = normalized.task_type
        request.voice = normalized.voice
        return None

    async def build(
        self, request: OpenAICreateSpeechRequest, sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        if request.ref_audio is None:
            return await super().build(request, sampling_params_list, has_inline_ref_audio)
        prepared = await super().build(request.model_copy(update={"ref_audio": None}), sampling_params_list, False)
        await _attach_reference(self, request, prepared)
        return prepared
