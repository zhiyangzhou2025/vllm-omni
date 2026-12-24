# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.model_executor.models.duopra.pipeline import DUOPRA_PIPELINE
from vllm_omni.model_executor.models.realtime_venus.pipeline import REALTIME_VENUS_OMNI_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_duopra_deploy_selects_own_pipeline_without_claiming_stock_minicpm(monkeypatch):
    config = SimpleNamespace(model_type="minicpmo", architectures=["MiniCPMO"], version="4.5")
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: config)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: config.model_type)
    path = "vllm_omni/deploy/duopra.yaml"
    selected = StageConfigFactory.get_pipeline_config("renamed", True, deploy_config_path=path)
    assert selected is DUOPRA_PIPELINE
    assert selected.stages == REALTIME_VENUS_OMNI_PIPELINE.stages
    assert selected.duplex_plugin == "vllm_omni.model_executor.models.duopra.duplex.DuopraDuplexPlugin"
    default = StageConfigFactory.get_pipeline_config("renamed", True)
    assert default.model_type == "minicpmo_4_5"


def test_duopra_deploy_reuses_venus_runtime_profile():
    duopra = load_deploy_config("vllm_omni/deploy/duopra.yaml")
    venus = load_deploy_config("vllm_omni/deploy/realtime_venus_omni.yaml")
    assert duopra.pipeline == "duopra"
    assert duopra.session_mode == "duplex"
    venus.pipeline = "duopra"
    assert duopra == venus
