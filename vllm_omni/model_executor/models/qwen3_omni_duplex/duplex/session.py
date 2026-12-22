# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session state for the Qwen3-Omni-Duplex Stage 0 plugin."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.input import (
    Qwen3OmniDuplexPcmBuffer,
    SystemAudioFeatures,
)


@dataclass(slots=True)
class Qwen3OmniDuplexSessionState(DefaultDuplexModelSessionState):
    """PCM buffering for one session. Window protocol state lives on the worker."""

    audio_buffer: Qwen3OmniDuplexPcmBuffer = field(default_factory=Qwen3OmniDuplexPcmBuffer)
    system_audio_features: tuple[SystemAudioFeatures, ...] = field(default=(), repr=False)
