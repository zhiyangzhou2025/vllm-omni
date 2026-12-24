# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import replace

from vllm_omni.model_executor.models.realtime_venus.pipeline import REALTIME_VENUS_OMNI_PIPELINE

DUOPRA_PIPELINE = replace(
    REALTIME_VENUS_OMNI_PIPELINE,
    model_type="duopra",
    default_deploy_config_name="duopra.yaml",
    # The checkpoint declares MiniCPMO. Select Duopra explicitly to preserve the stock fallback.
    hf_architectures=(),
    duplex_plugin="vllm_omni.model_executor.models.duopra.duplex.DuopraDuplexPlugin",
)
