# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-TTS Talker with Sophon's reference-conditioned CustomVoice prefill."""

from collections.abc import Iterable, Iterator
from copy import copy
from typing import Any

import torch
from vllm.config import VllmConfig

from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

from . import REFERENCE_AUDIO_KEY, check_reference_duration


class SophonPromptEmbedsBuilder:
    """保留原生文本投影和分片逻辑，仅隔离参考音色的预填充。"""

    def __init__(self, builder: Qwen3TTSPromptEmbedsBuilder):
        self._builder = builder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._builder, name)

    def custom_voice_prompt_rows(self, info_dict: dict[str, Any]):
        # MRv2 首次预填充不能绕过声纹提取，后续分片仍复用请求自己的完整提示。
        if REFERENCE_AUDIO_KEY in info_dict:
            return None
        return self._builder.custom_voice_prompt_rows(info_dict)

    def build_prompt_embeds(
        self, *, task_type: str, info_dict: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, int | None, torch.Tensor | None]:
        base = self._builder
        if REFERENCE_AUDIO_KEY not in info_dict:
            return base.build_prompt_embeds(task_type=task_type, info_dict=info_dict)
        if task_type != "CustomVoice":
            raise ValueError("Sophon-TTS-Flash reference audio requires CustomVoice")

        wav, sr = base.normalize_ref_audio(info_dict[REFERENCE_AUDIO_KEY])
        check_reference_duration(len(wav), sr)
        speaker = base._speaker_field(info_dict).lower().strip()
        speaker_id = base._talker_config.spk_id[speaker]
        embedding = base.extract_speaker_embedding(wav, sr).reshape(1, 1, base._talker_config.hidden_size)

        # 浅拷贝共享模型、分词器和按请求索引的文本投影；三个音色映射只活到本次构建结束。
        local = copy(base)
        local._speaker_embed_cache = {(str(base._device()), speaker): (speaker_id, embedding)}
        local._custom_voice_prompt_cache = {}
        local._cv_fast_keys = {}
        return local.build_prompt_embeds(task_type=task_type, info_dict=info_dict)


class SophonTTSFlashTalker(Qwen3TTSTalkerForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        if getattr(config, "tts_model_type", None) != "custom_voice":
            raise ValueError("Sophon-TTS-Flash requires its CustomVoice checkpoint")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Sophon-TTS-Flash requires prefix caching to be disabled")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._prompt_builder = SophonPromptEmbedsBuilder(self._prompt_builder)

    def capture_auxiliary_graphs(self) -> None:
        """Pre-compile the code predictor's frame-local KV graphs before the stage serves.

        The worker calls this after KV cache planning (via ``_maybe_activate_jit_monitor``),
        so the compilation sees the final serving memory budget.  Without this hook the
        first request triggers the same compilation inline, adding ~22 s to cold-start
        latency (U14).

        ``release_auxiliary_graphs`` is intentionally absent: the compiled graphs are not
        CUDA-graph pools and cannot be released, so the worker's
        ``_profile_auxiliary_graph_memory`` path is skipped (it requires both hooks).
        """
        self.code_predictor._setup_compile()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        expected = {f"speaker_encoder.{name}" for name, _ in self.speaker_encoder.named_parameters()}

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                expected.discard(name)
                yield name, weight
            if expected:
                raise ValueError("Sophon-TTS-Flash checkpoint is missing speaker encoder weights")

        return super().load_weights(checked_weights())
