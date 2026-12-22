# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_omni_duplex.mrv2_state import Qwen3OmniDuplexTalkerState
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


@pytest.mark.cpu
def test_talker_readmission_preserves_only_continuation_state(monkeypatch):
    state = Qwen3OmniDuplexTalkerState.__new__(Qwen3OmniDuplexTalkerState)
    state.intermediate_buffer = buffer = OmniIntermediateBuffer(2)
    state._continuations = {}
    state._mtp_state = mtp = SimpleNamespace(
        ready={}, embeds=torch.tensor([[2.0], [3.0]]), _mtp_generators={}, _mtp_seeded=set()
    )
    monkeypatch.setattr(OmniModelState, "add_request", lambda _, index, data: buffer.add_request(index, data))

    def remove(_, req_id):
        if (index := buffer.req_id_to_index.get(req_id)) is not None:
            buffer.remove_request(index)
            mtp.ready.pop(index, None)
            mtp._mtp_generators.pop(req_id, None)
            mtp._mtp_seeded.discard(req_id)

    monkeypatch.setattr(OmniModelState, "remove_request", remove)

    def admit(slot, req_id, window, turn_start, **payload):
        data = SimpleNamespace(
            req_id=req_id,
            mm_features=None,
            model_intermediate_buffer={
                **payload,
                "meta": {"duplex_talker_window": window, "duplex_talker_turn_start": turn_start},
            },
        )
        state.add_request(slot, data)

    admit(0, "a", 0, True)
    admit(1, "b", 0, True)
    state._mtp_state.ready = {0: "a", 1: "b"}
    buffer.update(0, {"hidden_states": {"trailing_text": torch.tensor([[14]]), "ignored": True}})
    buffer.update(0, {"meta": {"prefill_consumed_text_tokens": 1, "decode_flag": True}})
    buffer.update(1, {"hidden_states": {"trailing_text": torch.tensor([[25]])}})

    state.remove_request("a")
    mtp.embeds[0].zero_()
    admit(0, "a", 1, False, hidden_states={"duplex_talker_append": [[17]]})
    assert mtp.embeds[0].tolist() == [2.0]
    assert mtp.ready[0] == "a"
    assert buffer.buffers[0]["hidden_states"]["trailing_text"].tolist() == [[14]]
    assert buffer.buffers[0]["hidden_states"]["duplex_talker_append"] == [[17]]
    assert "ignored" not in buffer.buffers[0]["hidden_states"]
    assert buffer.buffers[0]["meta"]["prefill_consumed_text_tokens"] == 1
    assert buffer.buffers[0]["meta"]["decode_flag"] is True
    assert buffer.buffers[0]["meta"]["duplex_talker_window"] == 1
    assert buffer.buffers[1]["hidden_states"]["trailing_text"].tolist() == [[25]]
    with pytest.raises(RuntimeError, match="Missing Talker continuation state"):
        admit(1, "a", 2, False)

    admit(0, "a", 2, True, hidden_states={"output": [[25]]})
    assert "trailing_text" not in buffer.buffers[0]["hidden_states"]
    assert "decode_flag" not in buffer.buffers[0]["meta"]
