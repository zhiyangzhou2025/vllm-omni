# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon-TTS-Flash conditioning contract for the shared Qwen3-TTS pipeline."""

MODEL_TYPE = "sophon_tts_flash"
TALKER_ARCH = "SophonTTSFlashTalker"
REFERENCE_AUDIO_KEY = "_sophon_tts_flash_reference_audio"


def check_reference_duration(samples: int, sample_rate: int) -> None:
    if sample_rate <= 0 or not sample_rate <= samples <= 12 * sample_rate:
        raise ValueError("Sophon-TTS-Flash requires 1–12 seconds of reference audio")
