# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors import qwen3_omni_duplex as duplex


@pytest.mark.cpu
@pytest.mark.parametrize("limit", [0, 2])
def test_codec_stream_context_resets_only_at_turn_boundary(monkeypatch, limit):
    monkeypatch.setattr(duplex, "_TURN_FRAMES", {})
    monkeypatch.setattr(duplex, "_TURN_STARTED", set())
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
    assert window("b", 4, 5) == (0, [4, 5])
    assert window("a", 2, 3) == (limit, [0, 1, 2, 3] if limit else [2, 3])
    duplex.mark_turn_start("a")
    assert window("a", 6, 7) == (0, [6, 7])
    assert window("b", 8, 9) == (limit, [4, 5, 8, 9] if limit else [8, 9])
