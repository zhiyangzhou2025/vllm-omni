# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
    Qwen3OmniDuplexForConditionalGeneration,
)
from vllm_omni.model_executor.stage_input_processors import qwen3_omni_duplex as duplex

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("limit", [0, 2])
def test_codec_stream_context_resets_only_at_turn_boundary(monkeypatch, limit):
    monkeypatch.setattr(duplex, "_TURN_CONTEXTS", {})
    transfer = SimpleNamespace(
        connector=SimpleNamespace(config={"extra": {"codec_chunk_frames": 2, "codec_left_context_frames": limit}}),
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
    )

    def window(req_id, a, b):
        req = SimpleNamespace(external_req_id=req_id)
        for value, finished in ((a, False), (b, True)):
            frame = {"codes": {"audio": torch.full((1, 16), value)}, "meta": {"codec_frame_valid": torch.ones(1)}}
            out = duplex.talker2code2wav_async_chunk(transfer, frame, req, finished)
            assert (out is not None) == finished
        transfer.code_prompt_token_ids.pop(req_id)
        return out.meta.left_context_size, out.codes.audio.reshape(16, -1)[0].tolist()

    duplex.mark_turn_start("a")
    assert window("a", 0, 1) == (0, [0, 1])
    duplex.mark_turn_start("b")
    assert window("b", 4, 5) == (0, [4, 5])
    assert window("a", 2, 3) == (limit, [0, 1, 2, 3] if limit else [2, 3])
    duplex.mark_turn_start("a")
    assert window("a", 6, 7) == (0, [6, 7])
    assert window("b", 8, 9) == (limit, [4, 5, 8, 9] if limit else [8, 9])


def test_talker_terminal_releases_codec_history_even_with_a_late_chunk(monkeypatch):
    monkeypatch.setattr(duplex, "_TURN_CONTEXTS", {})
    talker = SimpleNamespace(model_stage="talker", _duplex_sampling_payloads={"a": {}, "b": {}})
    transfer = SimpleNamespace(
        connector=SimpleNamespace(config={"extra": {"codec_chunk_frames": 1, "codec_left_context_frames": 2}}),
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
    )

    def chunk(req_id, value):
        frame = {"codes": {"audio": torch.full((1, 16), value)}, "meta": {"codec_frame_valid": torch.ones(1)}}
        out = duplex.talker2code2wav_async_chunk(transfer, frame, SimpleNamespace(external_req_id=req_id))
        transfer.code_prompt_token_ids.pop(req_id)
        return out.meta.left_context_size, out.codes.audio.reshape(16, -1)[0].tolist()

    for req_id, value in (("a", 1), ("b", 4)):
        duplex.mark_turn_start(req_id)
        assert chunk(req_id, value) == (0, [value])
    processor = duplex._qwen3_omni.talker2code2wav_async_chunk

    def close_while_processing(*args, **kwargs):
        Qwen3OmniDuplexForConditionalGeneration._finish_duplex_requests(talker, {"a"})
        return processor(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(duplex._qwen3_omni, "talker2code2wav_async_chunk", close_while_processing)
        assert chunk("a", 2) == (1, [1, 2])
    assert "a" not in duplex._TURN_CONTEXTS and "a" not in talker._duplex_sampling_payloads
    assert chunk("a", 3) == (0, [3])
    assert "a" not in duplex._TURN_CONTEXTS
    assert chunk("b", 5) == (1, [4, 5])
    duplex.mark_turn_start("a")
    assert chunk("a", 9) == (0, [9])
