# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import torch

from vllm_omni.model_executor.models.qwen3_omni.talker_sampler import Qwen3OmniTalkerSampler
from vllm_omni.worker_v2.omni_sampler import OmniSampler


class Qwen3OmniDuplexThinkerSampler(OmniSampler):
    """Constrain only real samples from duplex windows on the MRv2 worker."""

    def __init__(self, base_sampler: Any, model: Any) -> None:
        super().__init__(base_sampler)
        self.model = model
        self._pending: tuple[tuple[str, ...], torch.Tensor, torch.Event | None] | None = None

    def __call__(self, logits: torch.Tensor, input_batch: Any):
        pending, self._pending = self._pending, None
        if pending is not None:
            request_ids, tokens, ready = pending
            if ready is not None:
                ready.synchronize()
            self.model._advance_windows(tokens, request_ids)

        payloads = self.model._duplex_sampling_payloads
        if not any(req_id in payloads for req_id in input_batch.req_ids):
            return self.base_sampler(logits, input_batch)
        if input_batch.num_draft_tokens:
            raise NotImplementedError("Qwen3-Omni-Duplex Thinker does not support speculative decoding")
        rows = []
        for i, req_id in enumerate(input_batch.req_ids):
            payload = payloads.get(req_id)
            if not isinstance(payload, Mapping):
                continue
            if (
                input_batch.is_prefilling_np[i]
                and input_batch.num_computed_prefill_tokens_np[i] + input_batch.num_scheduled_tokens[i]
                < input_batch.prefill_len_np[i]
            ):
                continue
            rows.append(SimpleNamespace(row_idx=i, request_id=req_id, payload=payload))
        if rows:
            self.model.prepare_duplex_sampling(logits, None, rows)
        output = self.base_sampler(logits, input_batch)
        if rows:
            # The runner consumes these IDs too. Own a copy before it can reuse them.
            sampled = output.sampled_token_ids[:, 0]
            is_cuda = sampled.device.type == "cuda"
            host = torch.empty(sampled.shape, dtype=sampled.dtype, pin_memory=is_cuda)
            host.copy_(sampled, non_blocking=is_cuda)
            ready = torch.Event(device=sampled.device) if is_cuda else None
            if ready is not None:
                ready.record()
            # Unselected rows cannot advance a duplex window, even on partial prefill.
            ids = [""] * len(input_batch.req_ids)
            for row in rows:
                ids[row.row_idx] = row.request_id
            self._pending = (tuple(ids), host, ready)
        return output


class Qwen3OmniDuplexTalkerSampler(Qwen3OmniTalkerSampler):
    """Keep the base Talker generator while enforcing duplex codec legality."""

    def __init__(self, base_sampler: Any, model: Any) -> None:
        super().__init__(base_sampler)
        self.model = model

    def __call__(self, logits: torch.Tensor, input_batch: Any):
        if input_batch.num_draft_tokens:
            raise NotImplementedError("Qwen3-Omni-Duplex Talker does not support speculative decoding")
        payloads = self.model._duplex_sampling_payloads
        rows = [
            SimpleNamespace(row_idx=i, request_id=req_id, payload=payloads.get(req_id))
            for i, req_id in enumerate(input_batch.req_ids)
        ]
        self.model.prepare_duplex_sampling(logits, None, rows)
        return super().__call__(logits, input_batch)
