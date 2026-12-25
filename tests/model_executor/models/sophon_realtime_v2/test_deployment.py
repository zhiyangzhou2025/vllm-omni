# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, load_duplex_plugin
from vllm_omni.engine.stage_init_utils import _resolve_model_tokenizer_paths
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio
from vllm_omni.model_executor.models.sophon_realtime_v2.pipeline import SOPHON_REALTIME_V2_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _deploy():
    pipeline = SOPHON_REALTIME_V2_PIPELINE
    resolved = VllmOmniConfig.from_pipeline_config(pipeline)
    plugin = load_duplex_plugin(pipeline.duplex_plugin, encode_audio)
    plugin.configure_pipeline(pipeline)
    plugin.configure_resolved_stages(resolved.stage_configs, local_full_pipeline=True)
    plugin.configure_async_chunk(enabled=resolved.stage_configs[1].connector_config.async_chunk)
    return plugin, resolved


def test_sophon_requests_only_new_audio_from_code2wav():
    plugin, _ = _deploy()
    defaults = (SamplingParams(), SamplingParams(), SamplingParams(max_tokens=65536))
    configured = plugin.configure_sampling_params(runtime_config={}, defaults=defaults)
    assert configured[:2] == defaults[:2]
    assert configured[2].output_kind == RequestOutputKind.DELTA
    assert configured[2].max_tokens == 65536
    assert defaults[2].output_kind == RequestOutputKind.CUMULATIVE


def test_sophon_deploy_uses_only_the_speech_connector(tmp_path):
    plugin, resolved = _deploy()
    stages = SOPHON_REALTIME_V2_PIPELINE.stages
    assert [s.input_sources for s in stages] == [(), (), (1,)]
    assert all(s.model_config.session_mode == "duplex" for s in resolved.stage_configs)
    thinker, talker, codec = (s.connector_config for s in resolved.stage_configs)
    assert not thinker.async_chunk and not thinker.input_connectors and not thinker.output_connectors
    assert not talker.input_connectors and not codec.output_connectors
    assert talker.output_connectors == {"to_stage_2": "speech"}
    assert codec.async_chunk and codec.input_connectors == {"from_stage_1": "speech"}
    assert [s.model_arch for s in stages] == [
        "DuplexJevHybridForConditionalGeneration",
        "SophonTTSFlashTalker",
        "Qwen3TTSCode2Wav",
    ]
    assert [s.stage_id for s in stages if s.owns_tokenizer] == [0]
    for directory in ("thinker", "talker"):
        (tmp_path / directory).mkdir()
    for stage, directory in zip(stages, ("thinker", "talker", "talker"), strict=True):
        args = {"model_subdir": stage.model_subdir, "tokenizer_subdir": stage.tokenizer_subdir}
        assert _resolve_model_tokenizer_paths(str(tmp_path), args) == str(tmp_path / directory)
        assert args["tokenizer"] == str(tmp_path / directory)
    caps = plugin.deployment_capabilities(max_sessions=2)
    assert caps.supports_realtime_endpoint and caps.supports_model_native_turn_policy
    assert not caps.supports_client_commit and not caps.optional_input_modalities
    assert not plugin.supports_input_clock
    with pytest.raises(DuplexRuntimeConfigError, match="three stages"):
        plugin.configure_resolved_stages(resolved.stage_configs[:1], local_full_pipeline=False)
    with pytest.raises(DuplexRuntimeConfigError, match="async_chunk"):
        plugin.configure_async_chunk(enabled=False)


@pytest.mark.asyncio
async def test_sophon_real_assets_and_session_options():
    root = os.environ.get("VLLM_OMNI_SOPHON_REALTIME_TEST_MODEL")
    if not root:
        pytest.skip("Set VLLM_OMNI_SOPHON_REALTIME_TEST_MODEL to the complete local checkpoint package")
    assert StageConfigFactory.try_infer_model_type(root, False) == "sophon_realtime"
    plugin, _ = _deploy()
    assert await plugin.prepare_runtime_config(
        DuplexSessionConfig(), model_config=SimpleNamespace(model=str(Path(root) / "thinker"))
    ) == {"language": "en", "voice": "chelsie"}
    assert plugin.runtime_config_for_update(
        DuplexSessionConfig(voice="Brand_ZH", extra_body={"language": "zh"}), {}
    ) == {
        "language": "zh",
        "voice": "brand_zh",
    }
    with pytest.raises(DuplexRuntimeConfigError, match="Unsupported Sophon voice"):
        plugin.runtime_config_for_update(DuplexSessionConfig(voice="alloy"), {})
    with pytest.raises(DuplexRuntimeConfigError, match="turn_detection=null"):
        plugin.runtime_config_for_update(
            DuplexSessionConfig(extra_body={"realtime_turn_detection": {"type": "server_vad"}}), {}
        )
