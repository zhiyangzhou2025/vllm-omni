# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import msgspec
import numpy as np
import pytest
import torch

from vllm_omni.engine import AdditionalInformationPayload
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.input import SystemAudioFeatures
from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
    Qwen3OmniDuplexForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import build_audio_window_prompt
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Thinker:
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32).reshape(-1, 1)

    def _process_audio_input(self, audio_input: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        features = audio_input["input_features"]
        assert tuple(features.shape) == (128, 48)
        assert int(audio_input["audio_feature_lengths"]) == 48
        return (torch.arange(6, dtype=torch.float32).reshape(6, 1),)


class _Stage0(Qwen3OmniDuplexForConditionalGeneration):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.model_stage = "thinker"
        self.thinker = _Thinker()
        self.calls = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.full((input_ids.shape[0], 1), -1.0)

    def _duplex_feature_extractor(self):
        def extract(samples, sampling_rate, return_tensors, return_attention_mask):
            assert samples.shape == (7680,) and sampling_rate == 16000
            assert return_tensors == "pt" and return_attention_mask is True
            self.calls += 1
            return type(
                "Features",
                (),
                {
                    "input_features": torch.zeros(1, 128, 3000),
                    "attention_mask": torch.cat([torch.ones(1, 48), torch.zeros(1, 2952)], dim=1),
                },
            )()

        return extract


def test_stage0_prefill_replaces_exact_audio_window() -> None:
    stage = _Stage0()
    payload = {"audio": np.zeros(7680, dtype=np.float32).tobytes(), "sample_rate_hz": 16000}
    info = {
        "duplex": {"data_plane": True, "model_type": "qwen3_omni_duplex", "payload": payload},
        "_omni_prompt_len": 9,
        "_omni_num_computed_tokens": 0,
    }

    token_ids, embeddings, updates = stage.thinker_preprocess(torch.ones(9, dtype=torch.long), None, **info)

    assert token_ids[0].item() == DUPLEX_TOKENS.unit_start
    assert token_ids[-1].item() == 151670
    assert embeddings.shape == (9, 1)
    assert embeddings[2:8].reshape(-1).tolist() == list(range(6))
    assert updates == {}
    assert stage.calls == 1


def test_stage0_decode_keeps_sampled_token_embedding() -> None:
    stage = _Stage0()
    info = {
        "duplex": {"data_plane": True, "model_type": "qwen3_omni_duplex", "payload": {}},
        "_omni_prompt_len": 9,
        "_omni_num_computed_tokens": 9,
    }

    token_ids, embeddings, updates = stage.thinker_preprocess(torch.tensor([DUPLEX_TOKENS.listen]), None, **info)

    assert token_ids.tolist() == [DUPLEX_TOKENS.listen]
    assert embeddings.tolist() == [[-1.0]]
    assert updates == {}
    assert stage.calls == 0


def test_prefill_keeps_prefix_tokens_and_replaces_only_the_window() -> None:
    stage = _Stage0()
    payload = {"audio": np.zeros(7680, dtype=np.float32).tobytes(), "sample_rate_hz": 16000}
    prefix = [11, 22, 33]
    info = {
        "duplex": {"data_plane": True, "model_type": "qwen3_omni_duplex", "payload": payload},
        "_omni_prompt_len": 12,
        "_omni_num_computed_tokens": 0,
    }

    token_ids, embeddings, updates = stage.thinker_preprocess(torch.tensor([*prefix, *([1] * 9)]), None, **info)

    assert token_ids[:3].tolist() == prefix
    assert embeddings[:3].reshape(-1).tolist() == [-1.0, -1.0, -1.0]
    assert token_ids[3].item() == DUPLEX_TOKENS.unit_start
    assert token_ids[-1].item() == 151670
    assert embeddings[5:11].reshape(-1).tolist() == list(range(6))
    assert updates == {}


def test_prefill_slices_system_audio_and_the_live_window(monkeypatch) -> None:
    stage = _Stage0()
    audio_calls = []

    def encode(features, feature_length):
        tag = int(features[0, 0])
        audio_calls.append(tag)
        if feature_length == 48:
            return stage.thinker._process_audio_input(
                {"input_features": features, "audio_feature_lengths": torch.tensor([feature_length])}
            )[0]
        return (tag + torch.arange(feature_length, dtype=torch.float32)).reshape(-1, 1)

    monkeypatch.setattr(stage, "_encode_audio_features", encode)
    positions = [
        SystemAudioFeatures(2, 6, torch.full((1, 4), 100.0), 4),
        SystemAudioFeatures(8, 11, torch.full((1, 3), 200.0), 3),
    ]
    prompt = build_audio_window_prompt(
        request_id="system-audio",
        fence=DuplexFence("session"),
        session_config={},
        runtime_config={"system_audio_spans": [[2, 6], [8, 11]]},
        seq=1,
        turn_seq=1,
        payload={"audio": np.zeros(7680, dtype=np.float32).tobytes(), "sample_rate_hz": 16000},
        final=False,
        prefix_token_ids=tuple(range(12)),
        system_audio_features=positions,
    )
    full_ids = torch.tensor(prompt["prompt_token_ids"])
    additional = serialize_additional_information(prompt["model_intermediate_buffer"])
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(additional), type=AdditionalInformationPayload)
    duplex = deserialize_additional_information(wire)["duplex"]
    assert duplex["session_config"] == {}
    assert duplex["runtime_config"] == {"system_audio_spans": [[2, 6], [8, 11]]}

    def preprocess(left, right, state):
        return stage.thinker_preprocess(
            full_ids[left:right], duplex=duplex, _omni_prompt_len=21, _omni_num_computed_tokens=left, **state
        )

    ids0, rows0, state = preprocess(0, 4, {})
    ids1, rows1, state = preprocess(4, 10, state)
    ids2, rows2, state = preprocess(10, 15, state)
    assert state == {"_duplex_partial_system_audio": None}
    ids3, rows3, _ = preprocess(15, 21, state)

    assert audio_calls[:3] == [100, 200, 0]
    assert rows0[:, 0].tolist() == [-1, -1, 100, 101]
    assert rows1[:, 0].tolist() == [102, 103, -1, -1, 200, 201]
    assert rows2[:2, 0].tolist() == [202, -1]
    assert torch.equal(torch.cat([ids0, ids1, ids2[:2]]), full_ids[:12])
    assert torch.cat([ids2[2:], ids3]).tolist() == [
        DUPLEX_TOKENS.unit_start,
        151669,
        *([DUPLEX_TOKENS.unit_start] * 6),
        151670,
    ]
    assert torch.cat([rows2[2:], rows3])[2:8, 0].tolist() == list(range(6))


def test_prefill_rejects_system_audio_with_wrong_row_count() -> None:
    stage = _Stage0()
    duplex = {"data_plane": True, "system_audio_features": [(1, 8, np.zeros((128, 48), np.float32).tobytes(), 48)]}
    with pytest.raises(ValueError, match="reserved embedding rows"):
        stage.thinker_preprocess(torch.arange(4), duplex=duplex, _omni_prompt_len=20)
