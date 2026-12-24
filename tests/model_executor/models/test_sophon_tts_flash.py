# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import detect_tts_model_type, resolve_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    IncrementalInputNotReadyError,
    PreparedRequest,
    SpeechServingContext,
    TTSCapabilities,
)
from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import Qwen3TTSAdapter
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig, Qwen3TTSTalkerConfig
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.model_executor.models.sophon_tts_flash import REFERENCE_AUDIO_KEY
from vllm_omni.model_executor.models.sophon_tts_flash.talker import SophonPromptEmbedsBuilder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_sophon_pipeline_only_routes_explicit_sophon_stage():
    qwen = OMNI_PIPELINES["qwen3_tts"]
    sophon = OMNI_PIPELINES["sophon_tts_flash"]
    assert sophon.stages[1] is qwen.stages[1]
    assert detect_tts_model_type(sophon.stages[0].model_stage, sophon.model_arch) == "sophon_tts_flash"
    assert detect_tts_model_type(qwen.stages[0].model_stage, qwen.model_arch) == "qwen3_tts"


@pytest.mark.parametrize(
    "language,instruct,incremental,speaker_row",
    [("English", "", False, 7), ("Auto", "", False, 6), ("English", "calm", True, 10)],
)
def test_sophon_reference_does_not_use_or_populate_builtin_prefix_cache(
    language, instruct, incremental, speaker_row, mocker
):
    tc = Qwen3TTSTalkerConfig(
        hidden_size=4,
        codec_nothink_id=10,
        codec_think_id=11,
        codec_think_bos_id=12,
        codec_think_eos_id=13,
        codec_pad_id=14,
        codec_bos_id=15,
        codec_language_id={"english": 16},
        spk_id={"chelsie": 17},
    )
    base = Qwen3TTSPromptEmbedsBuilder(
        config=Qwen3TTSConfig(tts_bos_token_id=50, tts_eos_token_id=51, tts_pad_token_id=52),
        talker_config=tc,
        model_path="",
        text_embedding=torch.nn.Embedding(64, 4),
        text_projection=torch.nn.Identity(),
        codec_embed=torch.nn.Embedding(64, 4),
        residual_code_embeddings=lambda: [],
        speaker_encoder=torch.nn.Identity(),
        tts_pad_embed=torch.ones(1, 4),
        encode_ref_audio_batch=lambda *args, **kwargs: [],
    )
    builder = SophonPromptEmbedsBuilder(base)
    mocker.patch.object(base, "extract_speaker_embedding", return_value=torch.full((4,), 20.0))
    base._text_tokenizer = mocker.Mock(return_value={"input_ids": torch.tensor([[1, 2, 3]])})
    info = {
        "text": ["hello"],
        "language": [language],
        "instruct": [instruct],
        "speaker": ["chelsie"],
        PRECOMPUTED_TEXT_IDS_KEY: [list(range(12))],
    }
    if incremental:
        info.update(non_streaming_mode=[False], input_stream={"token_ids": [3, 4, 5, 6], "final": False})
    reference = [[np.zeros(24000, dtype=np.float32), 24000]]
    with torch.inference_mode():
        control, trailing, *_ = builder.build_prompt_embeds(task_type="CustomVoice", info_dict=dict(info))
        clone_info = {**info, REFERENCE_AUDIO_KEY: reference}
        if not incremental:
            assert base._cached_custom_voice_entry(info, "hello", language) is not None
            fast = mocker.spy(base, "custom_voice_prompt_rows")
            assert builder.custom_voice_prompt_rows(clone_info) is None
            fast.assert_not_called()
            base._batched_text_embeds["clone"] = base._text_embedding(torch.tensor([[3, 4, 5, 6]]))
            clone_info["req_id"] = "clone"
        clone, clone_trailing, *_ = builder.build_prompt_embeds(task_type="CustomVoice", info_dict=clone_info)
        assert not base._batched_text_embeds
        repeated, *_ = builder.build_prompt_embeds(task_type="CustomVoice", info_dict=dict(info))
    assert torch.equal(control, repeated)
    assert torch.equal(trailing, clone_trailing)
    assert (control != clone).any(dim=-1).nonzero().reshape(-1).tolist() == [speaker_row]
    assert torch.equal(clone[speaker_row], torch.full((4,), 21.0))
    assert len(base._custom_voice_prompt_cache) == int(not incremental)


@pytest.mark.asyncio
async def test_sophon_reference_resolved_once_after_incremental_input_is_ready(mocker):
    params = {}
    prepared = PreparedRequest(prompt={"additional_information": params}, tts_params=params)
    native = mocker.AsyncMock()
    native.build.side_effect = [IncrementalInputNotReadyError(), prepared]
    mocker.patch.object(Qwen3TTSAdapter, "create_incremental_input", return_value=native)
    resolve = mocker.AsyncMock(return_value=(np.zeros(24000, dtype=np.float32), 24000, "ref"))
    server = SimpleNamespace(_resolve_ref_audio_array=resolve)
    adapter = resolve_adapter("sophon_tts_flash")(SpeechServingContext(server=server, engine_client=None))
    request = OpenAICreateSpeechRequest(input="hello", ref_audio="data:audio/wav;base64,AA==")
    stream = await adapter.create_incremental_input(request)
    with pytest.raises(IncrementalInputNotReadyError):
        await stream.build("h", final=False)
    resolve.assert_not_awaited()
    result = await stream.build("hello", final=False)
    assert result.prompt["additional_information"][REFERENCE_AUDIO_KEY][0][1] == 24000
    await stream.append("id", " world", final=True)
    native.append.assert_awaited_once_with("id", " world", final=True)
    resolve.assert_awaited_once_with(request.ref_audio)


@pytest.mark.parametrize(
    "task_type, x_vector, accepted",
    [(None, None, True), ("CustomVoice", True, True), ("Base", True, False), ("CustomVoice", False, False)],
)
def test_sophon_api_admits_reference_only_on_custom_voice(task_type, x_vector, accepted, mocker):
    config = SimpleNamespace(hf_config=SimpleNamespace(tts_model_type="custom_voice"))
    engine = SimpleNamespace(model_config=config)
    server = SimpleNamespace(
        engine_client=engine,
        uploaded_speakers={},
        _get_available_speakers=lambda: {"chelsie"},
        _validate_ref_audio_format=mocker.Mock(return_value=None),
    )
    adapter = resolve_adapter("sophon_tts_flash")(SpeechServingContext(server=server, engine_client=engine))
    adapter.capabilities = TTSCapabilities(supported_speakers=frozenset({"chelsie"}))
    request = OpenAICreateSpeechRequest(
        input="hello", task_type=task_type, x_vector_only_mode=x_vector, ref_audio="data:audio/wav;base64,AA=="
    )
    assert (adapter.validate(request) is None) is accepted
    if accepted:
        assert (request.task_type, request.voice) == ("CustomVoice", "chelsie")
