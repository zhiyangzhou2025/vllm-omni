# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.core.sched.output import NewRequestData

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


@dataclass
class _Continuation:
    buffer: dict[str, Any]
    frame: torch.Tensor
    generator: torch.Generator | None
    seeded: bool


class Qwen3OmniDuplexTalkerState(OmniModelState):
    """Preserve Talker state across the MRv2 remove/add of a continuation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._continuations: dict[str, _Continuation] = {}

    def remove_request(self, req_index_or_id: int | str) -> None:
        # 续窗重入时，MRv2 先按 ID 移除旧 slot；终态和抢占则由 Omni 先按 slot 移除。
        if isinstance(req_index_or_id, str):
            req_id = req_index_or_id
            slot = self.intermediate_buffer.req_id_to_index.get(req_id)
            mtp = self._mtp_state
            if slot is not None and mtp.ready.get(slot) == req_id:
                buffer = self.intermediate_buffer.buffers[slot]
                if buffer.get("meta", {}).get("duplex_talker_window") is not None:
                    assert mtp.embeds is not None
                    self._continuations[req_id] = _Continuation(
                        buffer, mtp.embeds[slot].clone(), mtp._mtp_generators.get(req_id), req_id in mtp._mtp_seeded
                    )
        super().remove_request(req_index_or_id)

    def on_requests_finished(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._continuations.pop(req_id, None)
        super().on_requests_finished(req_ids)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        payload = getattr(new_req_data, "model_intermediate_buffer", None) or {}
        meta = payload.get("meta", {})
        req_id = new_req_data.req_id
        previous = self._continuations.pop(req_id, None)
        super().add_request(req_index, new_req_data)
        if meta.get("duplex_talker_window") is None or meta.get("duplex_talker_turn_start") is not False:
            return
        if previous is None:
            raise RuntimeError(f"Missing Talker continuation state for request {req_id!r}")
        current = self.intermediate_buffer.buffers[req_index]
        # 尚未消费的旧文本留在队首；新窗的元数据及新文本由上游交接。
        for section, keys in (
            ("hidden_states", ("trailing_text", "last")),
            ("meta", ("prefill_consumed_text_tokens", "decode_flag", "num_processed_tokens")),
        ):
            old = previous.buffer.get(section, {})
            current.setdefault(section, {}).update({key: old[key] for key in keys if key in old})
        mtp = self._mtp_state
        assert mtp.embeds is not None
        mtp.embeds[req_index].copy_(previous.frame)
        mtp.ready[req_index] = req_id
        if previous.seeded:
            mtp._mtp_seeded.add(req_id)
            mtp._mtp_generators[req_id] = previous.generator
