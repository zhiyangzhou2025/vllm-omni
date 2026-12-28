# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind the Sophon session controller to the three-stage deployment."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn

from transformers import AutoTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
    EncodeAudio,
)
from vllm_omni.model_executor.common.duplex.data_plane import CumulativeAudioTextDataPlane
from vllm_omni.model_executor.common.duplex.pcm_buffer import FixedFramePcmAppendBuffer
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig, Qwen3TTSTalkerConfig
from vllm_omni.model_executor.models.qwen3_tts.streaming_tokenizer import Qwen3TTSStreamingTokenizerSpec

from .audio_input import SOPHON_INPUT_RATE
from .pcm_controller import SophonPcmController
from .prompts import SophonPromptBuilder
from .stage0 import SophonStage0
from .talker_input import SophonTalkerInput

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

_DEFAULT_VOICE = "chelsie"


@dataclass(frozen=True)
class _Assets:
    prompts: SophonPromptBuilder
    tokenizer_spec: Qwen3TTSStreamingTokenizerSpec
    talker: Qwen3TTSTalkerConfig
    identity: str
    instructions: str

    @classmethod
    def load(cls, thinker: Path) -> _Assets:
        root = thinker.parent
        talker = root / "talker"
        prompts = root / "prompts"
        builder = SophonPromptBuilder(
            AutoTokenizer.from_pretrained(thinker, local_files_only=True),
            (thinker / "chat_template_cowork.jinja").read_text(encoding="utf-8"),
        )
        tokenizer = AutoTokenizer.from_pretrained(talker, local_files_only=True, use_fast=True, padding_side="left")
        spec = Qwen3TTSStreamingTokenizerSpec(tokenizer.backend_tokenizer)
        cfg = Qwen3TTSConfig.from_pretrained(talker, local_files_only=True)
        if cfg.tts_model_type.lower() != "custom_voice" or _DEFAULT_VOICE not in cfg.talker_config.spk_id:
            raise ValueError("Sophon requires a CustomVoice Talker with the chelsie speaker")
        return cls(
            builder,
            spec,
            cfg.talker_config,
            (prompts / "about.txt").read_text(encoding="utf-8").strip(),
            (prompts / "system_en.txt").read_text(encoding="utf-8").strip(),
        )


class SophonDuplexPlugin(DuplexModelPlugin):
    plugin_id = "sophon_realtime_v2"

    def __init__(self, encode_audio: EncodeAudio) -> None:
        self._encode_audio = encode_audio
        self.data_plane = CumulativeAudioTextDataPlane(encode_audio)
        self._assets: _Assets | None = None
        self._assets_lock = asyncio.Lock()
        self._max_model_len = 0

    def configure_resolved_stages(self, stages: Sequence[StageConfigType], *, local_full_pipeline: bool) -> None:
        if not local_full_pipeline or [stage.stage_id for stage in stages] != [0, 1, 2]:
            raise DuplexRuntimeConfigError("Sophon requires all three stages in one deployment")
        limit = stages[1].scheduler_config.max_model_len
        if limit is None or limit < 2:
            raise DuplexRuntimeConfigError("Sophon requires an explicit positive Talker max_model_len")
        self._max_model_len = limit

    def configure_async_chunk(self, *, enabled: bool) -> None:
        if not enabled:
            raise DuplexRuntimeConfigError("Sophon requires async_chunk for incremental synthesis")

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return DuplexCapabilities(
            supports_model_native_turn_policy=True,
            supports_external_turn_signal=False,
            supports_client_commit=False,
            supports_playback_ack=False,
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=False,
            supports_turn_commit_only=False,
            optional_input_modalities=frozenset(),
            supports_stage_connector_handoff=True,
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=max_sessions > 1,
            supports_multi_session_same_replica=max_sessions > 1,
            tool_mode="declared",
            function_call_output_continuation="automatic",
            max_tools=None,
            adapter_patterns=["chunk_group_append"],
            signal_sources=["model_native"],
            stage_handoff_transport="stage_connector",
            chunk_period_ms=20,
            target_barge_in_latency_ms=None,
        )

    def create_session_state(self) -> DefaultDuplexModelSessionState:
        # The controller owns PCM; retain the framework's empty buffer for generic cleanup.
        return DefaultDuplexModelSessionState(
            audio_buffer=FixedFramePcmAppendBuffer(
                sample_rate_hz=SOPHON_INPUT_RATE, frame_samples=320, chunk_period_ms=20
            )
        )

    def configure_sampling_params(
        self, *, runtime_config: dict[str, object], defaults: tuple[object, ...]
    ) -> tuple[object, ...]:
        if len(defaults) != 3 or not isinstance(defaults[2], SamplingParams):
            return defaults
        # Code2Wav returns new samples per window. Drain them once for the WS writer.
        codec = defaults[2].clone()
        codec.output_kind = RequestOutputKind.DELTA
        return (*defaults[:2], codec)

    def plan_append(self, **kwargs: object) -> NoReturn:
        raise RuntimeError("Sophon PCM is handled by the session controller")

    def decide_output(self, **kwargs: object) -> None:
        # All production output goes through private stages or SessionTextStreams.
        return None

    def _runtime(self, config: DuplexSessionConfig) -> dict[str, object]:
        assert self._assets is not None
        language = config.extra_body.get("language", "en")
        if language not in ("en", "zh"):
            raise DuplexRuntimeConfigError("Sophon language must be en or zh")
        voice = (config.voice or _DEFAULT_VOICE).strip().lower()
        if voice not in self._assets.talker.spk_id:
            raise DuplexRuntimeConfigError(f"Unsupported Sophon voice: {voice!r}")
        if config.extra_body.get("realtime_turn_detection") is not None:
            raise DuplexRuntimeConfigError("Sophon requires turn_detection=null")
        result: dict[str, object] = {"language": language, "voice": voice}
        tools = config.extra_body.get("realtime_tools")
        if isinstance(tools, list):
            result["sophon_tools"] = list(tools)
        return result

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        updated = self._runtime(config)
        # Carry forward any pending tool result so it survives a session.update.
        pending = current.get("sophon_tool_result")
        if pending is not None:
            updated["sophon_tool_result"] = pending
        return updated

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        """Recognise a tool call recorded by SophonStage0 in model_result.

        Stage0 sets ``sophon_call_name`` and ``sophon_call_arguments`` in the
        multimodal output dict when the Thinker emits a ``<tool_call>`` block.
        Returns ``{"call_id": ..., "name": ..., "arguments": ...}`` or None.
        """
        name = model_result.get("sophon_call_name")
        if not isinstance(name, str) or not name:
            return None
        arguments = model_result.get("sophon_call_arguments", "")
        if not isinstance(arguments, str):
            import json as _json
            arguments = _json.dumps(arguments, ensure_ascii=False)
        call_id = model_result.get("sophon_call_id", "")
        if not isinstance(call_id, str) or not call_id:
            return None
        return {"call_id": call_id, "name": name, "arguments": arguments}

    def runtime_config_for_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        item: Mapping[str, object],
        *,
        history_len: int | None = None,
    ) -> dict[str, object]:
        """Fold the tool result into runtime config so the next thinker call can use it."""
        updated = dict(current)
        updated["sophon_tool_result"] = {
            "call_id": item.get("call_id", ""),
            "name": item.get("name", ""),
            "arguments": item.get("arguments", ""),
            "output": item.get("output", ""),
        }
        return updated

    def note_published_function_call(
        self,
        runtime_config: Mapping[str, object],
        *,
        call_id: str,
        history_len: int,
    ) -> dict[str, object]:
        updated = dict(runtime_config)
        updated["sophon_last_call_id"] = call_id
        return updated

    def on_tool_call_settled(self, settlement: object) -> None:
        # No session-level bookkeeping needed beyond what runtime_config carries.
        pass

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        async with self._assets_lock:
            if self._assets is None:
                if model_config is None or not self._max_model_len:
                    raise DuplexRuntimeConfigError("Sophon stages are not configured")
                try:
                    self._assets = await asyncio.to_thread(_Assets.load, Path(model_config.model))
                except (OSError, ValueError) as exc:
                    raise DuplexRuntimeConfigError("Sophon requires a complete local v2 checkpoint package") from exc
        return self._runtime(config)

    def create_pcm_controller(self, runner: DuplexSessionRunner) -> SophonPcmController:
        assets = self._assets
        assert assets is not None

        def make_talker_input() -> SophonTalkerInput:
            return SophonTalkerInput(
                assets.tokenizer_spec,
                assets.talker,
                voice=str(runner.session.runtime_config["voice"]),
                max_model_len=self._max_model_len,
            )

        def language() -> Literal["en", "zh"]:
            return "zh" if runner.session.runtime_config["language"] == "zh" else "en"

        return SophonPcmController(
            runner,
            SophonStage0(runner.private_stages, assets.prompts),
            make_talker_input,
            encode_audio=self._encode_audio,
            identity=assets.identity,
            language=language,
            question_language="zh",
            default_instructions=assets.instructions,
            timeout_s=40.0,
            check_timeout_s=10.0,
        )
