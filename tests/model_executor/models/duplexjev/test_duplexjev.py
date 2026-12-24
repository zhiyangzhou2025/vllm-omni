# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import WhisperFeatureExtractor

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.model_executor.models.duplexjev.model import (
    DuplexJevAudioTower,
    DuplexJevHybridForConditionalGeneration,
)
from vllm_omni.model_executor.models.duplexjev.pipeline import DUPLEXJEV_PIPELINE
from vllm_omni.model_executor.models.duplexjev.processing import DuplexJevProcessor
from vllm_omni.transformers_utils.configs.duplexjev import Qwen3ASREncoderConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("arch", DUPLEXJEV_PIPELINE.hf_architectures)
def test_checkpoint_architecture_selects_duplexjev(tmp_path, arch):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "ultravox",
                "architectures": [arch],
                "audio_config": {"model_type": "qwen3_asr_encoder_portable"},
                "text_config": {"model_type": "qwen3"},
            }
        )
    )
    config = StageConfigFactory.get_hf_config(str(tmp_path), False)
    assert isinstance(config.audio_config, Qwen3ASREncoderConfig)
    pipeline = StageConfigFactory.get_pipeline_config(str(tmp_path), False)
    assert pipeline == DUPLEXJEV_PIPELINE
    assert not pipeline.model_arch and pipeline.stages[0].model_arch is None


def test_plain_ultravox_not_routed_to_duplexjev(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "ultravox",
                "architectures": ["UltravoxModel"],
                "audio_config": {"model_type": "whisper"},
                "text_config": {"model_type": "qwen3"},
            }
        )
    )
    assert StageConfigFactory.get_hf_config(str(tmp_path), False) is not None
    assert StageConfigFactory.get_pipeline_config(str(tmp_path), False) != DUPLEXJEV_PIPELINE


class _Tokenizer:
    eos_token = "<eos>"

    def get_vocab(self):
        return {self.eos_token: 7}

    def __call__(self, parts, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [[ord(char) for char in part] for part in parts]}


@pytest.mark.parametrize(("align", "mel_len"), [(True, 16), (False, 2)])
def test_short_audio_padding(align, mel_len):
    processor = DuplexJevProcessor(WhisperFeatureExtractor(feature_size=128), _Tokenizer(), align=align)
    output = processor(text="<|audio|>", audio=np.zeros(1, dtype=np.float32))
    assert output.audio_lens.tolist() == [mel_len]
    assert output.input_ids.tolist() == [[7]]


def test_full_length_chunks_and_audio_placeholders():
    processor = DuplexJevProcessor(
        WhisperFeatureExtractor(feature_size=128), _Tokenizer(), full_length=True, align=False
    )
    output = processor(
        text="a<|audio|>b<|audio|>c",
        audio=[np.zeros(480160, dtype=np.float32), np.zeros(320, dtype=np.float32)],
        include_audio_num_chunks=True,
    )
    assert output.audio_values.shape == (3, 128, 3000)
    assert output.audio_lens.tolist() == [3000, 1, 2]
    assert output.audio_num_chunks.tolist() == [2, 1]
    assert output.audio_token_len.tolist() == [195, 1, 1]
    assert output.audio_token_start_idx.tolist() == [1, 196, 198]
    assert output.input_ids.tolist() == [[ord("a"), *([7] * 196), ord("b"), 7, ord("c")]]


def test_tower_does_not_mix_valid_frames_between_clips():
    encoder = DuplexJevAudioTower(
        Qwen3ASREncoderConfig(
            d_model=8,
            encoder_layers=1,
            encoder_attention_heads=2,
            downsample_hidden_size=4,
            encoder_ffn_dim=16,
        )
    ).eval()
    features = torch.randn(2, 128, 100, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        batch = encoder(features, torch.tensor([100, 8]))
        short = encoder(features[1:2, :, :8], torch.tensor([8]))
    torch.testing.assert_close(batch[1, :1], short[0])
    torch.testing.assert_close(batch[1, 1:], torch.zeros_like(batch[1, 1:]))


def test_hybrid_audio_positions_use_sequence_offsets():
    positions, delta = DuplexJevHybridForConditionalGeneration.get_mrope_input_positions(
        None, [11, 99, 99, 12], [SimpleNamespace()]
    )
    assert delta == 0
    assert positions.tolist() == [[0, 1, 2, 3]] * 3
