# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon Realtime v2 reuses the independently deployable model stages."""

from dataclasses import replace

from vllm_omni.config.stage_config import PipelineConfig
from vllm_omni.model_executor.models.duplexjev.pipeline import DUPLEXJEV_PIPELINE
from vllm_omni.model_executor.models.sophon_tts_flash.pipeline import SOPHON_TTS_FLASH_PIPELINE

_THINKER = DUPLEXJEV_PIPELINE.stages[0]
_TALKER, _CODEC = SOPHON_TTS_FLASH_PIPELINE.stages

# Resolver path: materialises the vision/ overlay onto thinker/ at startup
# (no-op for packages without a vision/ subdirectory).
_CHECKPOINT = "vllm_omni.model_executor.models.sophon_realtime_v2.checkpoint"

SOPHON_REALTIME_V2_PIPELINE = PipelineConfig(
    model_type="sophon_realtime",
    default_deploy_config_name="sophon_realtime_v2.yaml",
    duplex_plugin="vllm_omni.model_executor.models.sophon_realtime_v2.duplex.plugin.SophonDuplexPlugin",
    stages=(
        replace(
            _THINKER,
            # Stage 0's model class must follow the checkpoint's config.json
            # ``architectures`` instead of a fixed name: the audio-only thinker
            # resolves to DuplexJevHybridForConditionalGeneration while the
            # vision overlay (checkpoint.resolve_sophon_thinker_vision)
            # materializes a config declaring DuplexJevVision35ForConditionalGeneration.
            # A hardcoded model_arch would be injected as an hf_overrides
            # ``architectures`` entry and force the audio-only class onto the
            # vision config, which then lacks vocab_size/audio_token_index and
            # crashes stage-init.
            model_arch=None,
            model_subdir="thinker",
            tokenizer_subdir="thinker",
            model_path_resolver=f"{_CHECKPOINT}.resolve_sophon_thinker_vision",
        ),
        # No Thinker -> Talker edge; the released reply opens Talker directly.
        replace(_TALKER, stage_id=1, owns_tokenizer=False, model_subdir="talker", tokenizer_subdir="talker"),
        replace(
            _CODEC,
            stage_id=2,
            input_sources=(1,),
            model_subdir="talker",
            tokenizer_subdir="talker",
            supports_duplex_mrv2=True,
        ),
    ),
)

