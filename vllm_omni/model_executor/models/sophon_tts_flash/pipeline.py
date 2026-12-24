# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon Talker with the existing Qwen3-TTS codec stage and hand-off."""

from dataclasses import replace

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE

from . import MODEL_TYPE, TALKER_ARCH

_TALKER, _CODEC = QWEN3_TTS_PIPELINE.stages
SOPHON_TTS_FLASH_PIPELINE = replace(
    QWEN3_TTS_PIPELINE,
    model_type=MODEL_TYPE,
    endpoint_restrictions=speech_only_endpoint_restrictions("Sophon-TTS-Flash"),
    default_deploy_config_name="sophon_tts_flash.yaml",
    model_arch=TALKER_ARCH,
    stages=(replace(_TALKER, model_stage=MODEL_TYPE, model_arch=TALKER_ARCH), _CODEC),
)
