# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

# The checkpoint's model_type is shared with Ultravox. Route by architecture,
# and leave model_arch unset so vLLM chooses dense or hybrid from the checkpoint.
DUPLEXJEV_PIPELINE = PipelineConfig(
    model_type="duplexjev",
    default_deploy_config_name="duplexjev.yaml",
    hf_architectures=("DuplexJevForConditionalGeneration", "DuplexJevHybridForConditionalGeneration"),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
        ),
    ),
)
