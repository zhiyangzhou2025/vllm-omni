# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import yaml

from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.talker_row import CODEC_FRAMES_PER_WINDOW
from vllm_omni.model_executor.models.qwen3_omni_duplex.pipeline import (
    QWEN3_OMNI_DUPLEX_PIPELINE,
    QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE,
    QWEN3_OMNI_DUPLEX_THINKER_PIPELINE,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CODEC_EOS_TOKEN_ID = 2150
PIPELINES = {
    "qwen3_omni_duplex_thinker.yaml": QWEN3_OMNI_DUPLEX_THINKER_PIPELINE,
    "qwen3_omni_duplex_talker_code2wav.yaml": QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE,
    "qwen3_omni_duplex_custom.yaml": QWEN3_OMNI_DUPLEX_PIPELINE,
    "qwen3_omni_duplex_custom_b2.yaml": QWEN3_OMNI_DUPLEX_PIPELINE,
    "qwen3_omni_duplex_custom_b4.yaml": QWEN3_OMNI_DUPLEX_PIPELINE,
}
DEPLOY_DIR = Path(__file__).parents[4] / "vllm_omni" / "deploy"
# The Talker is served only through the Talker+Code2Wav pair, so its own
# settings are asserted on the stage that topology carries.
TALKER_STAGE = QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE.stages[0]


@pytest.mark.parametrize("name", PIPELINES, ids=lambda n: n.removesuffix(".yaml"))
def test_each_debugging_topology_numbers_its_stages_from_zero(name: str) -> None:
    pipeline = PIPELINES[name]
    # The orchestrator indexes stage pools by stage_id and refuses a topology
    # whose ids are not zero-based and contiguous, so a pipeline that serves one
    # module on its own puts that module at position 0 -- whatever its number in
    # the eventual three-stage deployment.
    assert [stage.stage_id for stage in pipeline.stages] == list(range(len(pipeline.stages)))
    # And the deploy YAML overrides stages by id, so naming a number the
    # topology does not reach would silently drop every setting under it.
    if pipeline is not QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE:
        deploy = yaml.safe_load((DEPLOY_DIR / name).read_text())
        assert deploy["pipeline"] == pipeline.model_type
        assert deploy["session_mode"] == "duplex"
        assert [int(stage["stage_id"]) for stage in deploy["stages"]] == list(range(len(pipeline.stages)))


@pytest.mark.parametrize(
    ("name", "sessions", "memory_utilization"),
    [
        ("qwen3_omni_duplex_custom.yaml", 8, (0.863, 0.11, 0.025)),
        ("qwen3_omni_duplex_custom_b2.yaml", 2, (0.825, 0.11, 0.07)),
        ("qwen3_omni_duplex_custom_b4.yaml", 4, (0.825, 0.11, 0.065)),
    ],
)
def test_single_gpu_profiles_keep_validated_capacity_and_graph_settings(
    name: str, sessions: int, memory_utilization: tuple[float, float, float]
) -> None:
    deploy = yaml.safe_load((DEPLOY_DIR / name).read_text())
    stages = deploy["stages"]
    assert deploy["duplex_session"]["max_sessions"] == sessions
    assert [stage["max_num_seqs"] for stage in stages] == [sessions] * 3
    assert [stage["devices"] for stage in stages] == ["0"] * 3
    assert [stage["enforce_eager"] for stage in stages] == [False, False, True]
    assert tuple(stage["gpu_memory_utilization"] for stage in stages) == memory_utilization
    assert deploy["enable_prefix_caching"] is False
    assert deploy["async_chunk"] is True
    assert stages[0]["async_chunk"] is False
    assert all(stage["async_scheduling"] is False for stage in stages)


def test_three_stage_pipeline_defaults_to_eight_sessions_on_one_gpu() -> None:
    name = QWEN3_OMNI_DUPLEX_PIPELINE.default_deploy_config_name
    assert name == "qwen3_omni_duplex_custom.yaml"
    deploy = yaml.safe_load((DEPLOY_DIR / name).read_text())
    assert deploy["duplex_session"]["max_sessions"] == 8
    assert [stage["devices"] for stage in deploy["stages"]] == ["0"] * 3


def test_both_window_protocol_stages_are_served_by_the_duplex_class() -> None:
    # The Thinker writes the window rows and the Talker reads them back, so one
    # class carries both halves of the protocol. The Talker takes no per-stage
    # override, so it is served by its pipeline's class.
    assert QWEN3_OMNI_DUPLEX_THINKER_PIPELINE.model_arch == "Qwen3OmniDuplexForConditionalGeneration"
    assert QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE.model_arch == "Qwen3OmniDuplexForConditionalGeneration"
    assert TALKER_STAGE.model_arch is None


def test_the_talker_stops_on_codec_eos_and_keeps_its_codes_undetokenized() -> None:
    assert TALKER_STAGE.sampling_constraints["stop_token_ids"] == [CODEC_EOS_TOKEN_ID]
    # Codec ids are not text; detokenizing them yields whatever shares the id.
    assert TALKER_STAGE.sampling_constraints["detokenize"] is False


def test_the_talker_spends_one_decode_step_per_codec_frame() -> None:
    # A resumable turn is not ended by exhausting max_tokens, so the budget
    # paces the turn one window at a time instead of capping it.
    assert TALKER_STAGE.sampling_constraints["max_tokens"] == CODEC_FRAMES_PER_WINDOW


def test_a_preempted_talker_turn_fails_instead_of_replaying() -> None:
    # Only the layer-0 codec id enters the token stream, so replaying the
    # prompt cannot rebuild the residual layers a resumed turn would need.
    assert TALKER_STAGE.recompute_preemption == "fail"
    # The Talker conditions on the Thinker's projected hidden state.
    assert TALKER_STAGE.requires_full_payload_input is True


def test_the_talker_hands_its_codes_down_instead_of_returning_them() -> None:
    talker, code2wav = QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE.stages

    # The runner calls a stage's postprocess only while some request still has a
    # downstream stage to feed, so the Talker's cross-step handoff --
    # talker_postprocess writing hidden_states["last"] for the code predictor --
    # survives only when it is not the final stage.
    assert talker.final_output is False
    assert talker.final_output_type is None
    assert code2wav.input_sources == (talker.stage_id,)
    assert code2wav.final_output is True
    assert code2wav.final_output_type == "audio"
    # The deploy streams codes down the async-chunk edge; the whole-turn edge
    # stays declared for a deploy that turns async_chunk off.
    assert talker.async_chunk_process_next_stage_input_func == (
        "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_async_chunk"
    )
    assert talker.custom_process_next_stage_input_func == (
        "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_full_payload"
    )
    # Code2Wav needs nothing the duplex protocol adds, so this one stage
    # overrides the pipeline-wide duplex class back to the official one.
    assert QWEN3_OMNI_DUPLEX_TALKER_CODE2WAV_PIPELINE.model_arch == "Qwen3OmniDuplexForConditionalGeneration"
    assert code2wav.model_arch == "Qwen3OmniMoeForConditionalGeneration"


def test_the_three_stage_topology_forwards_hidden_states_and_keeps_turn_frames() -> None:
    thinker, talker, code2wav = QWEN3_OMNI_DUPLEX_PIPELINE.stages

    # The Talker projects the Thinker's rows, so the Thinker forwards them.
    assert thinker.engine_output_type == "latent"
    assert thinker.final_output_type == "text"
    # The plugin is what turns a closed speak window into the next Talker step.
    assert talker.custom_process_input_func == (
        "vllm_omni.model_executor.stage_input_processors.qwen3_omni_duplex.thinker2talker"
    )
    # No connector feeds the Talker, so it does not wait for a full payload.
    assert talker.requires_full_payload_input is False
    # The shared streamed edge restarts its frame cache per window; the duplex
    # wrapper keeps the turn's frames.
    assert talker.async_chunk_process_next_stage_input_func == (
        "vllm_omni.model_executor.stage_input_processors.qwen3_omni_duplex.talker2code2wav_async_chunk"
    )
    assert talker.input_sources == (0,)
    assert code2wav.input_sources == (1,)
    assert code2wav.model_arch == "Qwen3OmniMoeForConditionalGeneration"
    assert QWEN3_OMNI_DUPLEX_PIPELINE.duplex_plugin.endswith("Qwen3OmniDuplexPlugin")


def test_the_thinker_stage_keeps_its_own_settings() -> None:
    (stage,) = QWEN3_OMNI_DUPLEX_THINKER_PIPELINE.stages

    assert stage.sampling_constraints == {"detokenize": True}
    assert stage.recompute_preemption == "fail"
    assert stage.requires_full_payload_input is False
    assert stage.scheduler_window_policy == (
        "vllm_omni.model_executor.models.qwen3_omni_duplex.window_kv."
        "Qwen3OmniDuplexSchedulerWindowPolicy"
    )
    thinker, talker, code2wav = QWEN3_OMNI_DUPLEX_PIPELINE.stages
    assert thinker.scheduler_window_policy == stage.scheduler_window_policy
    assert talker.scheduler_window_policy is code2wav.scheduler_window_policy is None
