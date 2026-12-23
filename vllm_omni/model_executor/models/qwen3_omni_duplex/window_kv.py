# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni-Duplex Stage 0 history compaction for MRv2.

The policy is deliberately Qwen-specific. It prefers a page-aligned cut at a
closed speaking turn, where only the system-prefix page needs patching. If
there is no aligned cut, the model-side hook repacks retained KV rows before
the next forward. Other models keep their normal streaming-session path.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.core.sched.window_policy import WindowOperation
from vllm_omni.engine.duplex.contracts import parse_duplex_resource_request_id
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import plan_history_trim, trimmed_prompt_tokens
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKENS

logger = init_logger(__name__)


class Qwen3OmniDuplexSchedulerWindowPolicy:
    """Compact Qwen Stage 0 history at page-aligned closed-turn boundaries."""

    def __init__(self) -> None:
        # A Qwen trim has a non-page-aligned system prefix. The worker must copy
        # the retained tail from the source page before that page is returned to
        # the block pool. Synchronous Stage 0 releases it after the worker has
        # completed the dispatch that consumes the re-anchor marker.
        self._pending_blocks: dict[str, tuple[Any, list[Any], str]] = {}

    @staticmethod
    def _duplex(update: Any, request: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
        for owner in (update, request):
            info = getattr(owner, "model_intermediate_buffer", None)
            duplex = info.get("duplex") if isinstance(info, dict) else None
            if isinstance(duplex, dict) and duplex.get("data_plane") is True:
                runtime = duplex.get("runtime_config")
                if isinstance(runtime, dict):
                    return info, duplex
        return None

    @staticmethod
    def _model_config(scheduler: Any) -> Any:
        return getattr(scheduler, "model_config", None) or getattr(
            getattr(scheduler, "vllm_config", None), "model_config", None
        )

    def _release_pending(self, request_id: str) -> None:
        pending = self._pending_blocks.pop(request_id, None)
        if pending is None:
            return
        block_pool, blocks, _session_id = pending
        if blocks:
            block_pool.free_blocks(reversed(blocks))
            logger.info(
                "Qwen duplex released request=%s blocks=%d source=%d",
                request_id,
                len(blocks),
                blocks[-1].block_id,
            )

    def _release_session_pending(self, session_id: str) -> None:
        for request_id, pending in list(self._pending_blocks.items()):
            if pending[2] == session_id:
                self._release_pending(request_id)

    def prepare_append(
        self,
        scheduler: Any,
        request: Any,
        update: Any,
        *,
        segment_output_ids: list[int],
        completed_terminator: int | None,
    ) -> int | None:
        """Trim an overflowing Qwen append and let the scheduler extend it normally."""
        del segment_output_ids, completed_terminator

        scheduler_config = getattr(getattr(scheduler, "vllm_config", None), "scheduler_config", None)
        if getattr(scheduler_config, "async_scheduling", False):
            return None
        if getattr(request, "num_in_flight_tokens", 0) or getattr(request, "num_output_placeholders", 0):
            return None
        if request.num_computed_tokens < request.num_prompt_tokens:
            return None
        if getattr(getattr(scheduler, "kv_cache_manager", None), "enable_caching", False):
            return None
        if getattr(request, "mm_features", None) or getattr(request, "block_hashes", None):
            return None

        prompt_ids = request.prompt_token_ids
        if not prompt_ids or len(prompt_ids) != request.num_prompt_tokens:
            return None
        if list(prompt_ids) != list(request._all_token_ids[: request.num_prompt_tokens]):
            return None

        payload = self._duplex(update, request)
        if payload is None:
            return None
        model_buffer, duplex = payload
        # MRv2 reconstructs MRoPE from the compact prompt on each append.
        # Restore the original positions even on appends without a new cut.
        cumulative_trim = int(getattr(request, "_duplex_trimmed_tokens", 0))
        if cumulative_trim:
            duplex["history_trim"] = {
                "prefix_tokens": int(getattr(request, "_duplex_trim_prefix_rows", 0)),
                "trimmed_tokens": cumulative_trim,
            }
            if getattr(update, "model_intermediate_buffer", None) is not model_buffer:
                update.model_intermediate_buffer = model_buffer
        runtime_config = duplex["runtime_config"]
        prefix_ids = runtime_config.get("system_prefix_token_ids")
        if not isinstance(prefix_ids, (list, tuple)) or not prefix_ids:
            return None
        prefix_tokens = len(prefix_ids)
        if list(prompt_ids[:prefix_tokens]) != list(prefix_ids):
            return None

        model_config = self._model_config(scheduler)
        max_model_len = int(
            getattr(scheduler, "max_model_len", None)
            or getattr(model_config, "max_model_len", 0)
            or 0
        )
        next_len = max(request.num_prompt_tokens, request.num_computed_tokens) + len(update.prompt_token_ids or ())
        sample_room = int(getattr(request.sampling_params, "max_tokens", 0) or 0)
        required_tokens = next_len + sample_room - max_model_len
        if required_tokens <= 0:
            return None

        coordinator = getattr(getattr(scheduler, "kv_cache_manager", None), "coordinator", None)
        managers = list(getattr(coordinator, "single_type_managers", ()) or ())
        if len(managers) != 1:
            return None
        group = managers[0]
        # MRv2's SingleTypeKVCacheManager exposes the group layout through its
        # concrete manager type; `kv_cache_spec` belongs to the scheduler's
        # KVCacheGroup and is not an attribute of the manager in the RC1 image.
        if type(group).__name__ != "FullAttentionManager":
            return None
        block_size = int(getattr(group, "block_size", 0) or 0)
        if not 0 < prefix_tokens < block_size:
            return None
        if request.request_id in self._pending_blocks:
            return None

        plan = plan_history_trim(
            prompt_ids,
            prefix_tokens=prefix_tokens,
            block_size=block_size,
            required_tokens=required_tokens,
            target_tokens=max(required_tokens, max_model_len // 4),
            max_removed_tokens=len(prompt_ids) - prefix_tokens - 2 * block_size,
            allow_unaligned=True,
        )
        if plan is None:
            return None

        blocks = list(getattr(group, "req_to_blocks", {}).get(request.request_id, ()))
        tail_start = prefix_tokens + plan.removed_tokens
        source_index = tail_start // block_size
        aligned = plan.removed_tokens % block_size == 0
        if aligned and (source_index <= 0 or source_index + 1 >= len(blocks)):
            return None
        block_pool = getattr(getattr(scheduler, "kv_cache_manager", None), "block_pool", None)
        if block_pool is None or not callable(getattr(block_pool, "free_blocks", None)):
            return None
        if len({block.block_id for block in blocks}) != len(blocks):
            return None
        if any(getattr(block, "ref_cnt", 1) != 1 for block in blocks):
            return None

        copy_plan: dict[str, int | list[int]]
        if aligned:
            retained = [blocks[0], *blocks[source_index + 1 :]]
            held = blocks[1 : source_index + 1]
            copy_plan = {"prefix_block_id": int(blocks[0].block_id)}
        else:
            computed = request.num_computed_tokens
            original_pages = (computed + block_size - 1) // block_size
            retained_rows = computed - plan.removed_tokens
            retained_pages = (retained_rows + block_size - 1) // block_size
            if len(blocks) < original_pages or retained_rows <= prefix_tokens:
                return None
            # Reuse the prefix page and the old tail pages as destinations.
            # A page can be both a source and a destination; the worker gathers
            # all source rows before overwriting any rows in that layer.
            skipped_pages = plan.removed_tokens // block_size
            end = skipped_pages + retained_pages
            retained = [blocks[0], *blocks[skipped_pages + 1 : end]]
            held = blocks[1 : skipped_pages + 1] + blocks[end:]
            copy_plan = {
                "repack_source_blocks": [int(block.block_id) for block in blocks[:original_pages]],
                "repack_target_blocks": [int(block.block_id) for block in retained],
                "repack_shift": plan.removed_tokens,
                "repack_rows": retained_rows,
            }
        source_block_id = int(blocks[source_index].block_id)

        group.req_to_blocks[request.request_id] = retained
        del request.prompt_token_ids[prefix_tokens:tail_start]
        del request._all_token_ids[prefix_tokens:tail_start]
        request.num_prompt_tokens -= plan.removed_tokens
        request.num_computed_tokens -= plan.removed_tokens
        request.block_hashes.clear()
        cached_blocks = getattr(group, "num_cached_block", None)
        if isinstance(cached_blocks, dict):
            cached_blocks.pop(request.request_id, None)

        request._duplex_trimmed_tokens = int(getattr(request, "_duplex_trimmed_tokens", 0)) + plan.removed_tokens
        request._duplex_trimmed_windows = int(getattr(request, "_duplex_trimmed_windows", 0)) + plan.removed_windows
        request._duplex_trim_prefix_rows = prefix_tokens
        # The normal append increments the generation after prepare_append.
        next_generation = int(getattr(request, "_omni_segment_generation", 0) or 0) + 1
        request._omni_window_output_update = (
            next_generation,
            {
                "qwen3_duplex_history_trim": torch.tensor(
                    [prefix_tokens, request._duplex_trimmed_tokens, request._duplex_trimmed_windows]
                )
            },
        )
        logger.info(
            "Qwen duplex trim request=%s windows=%d removed=%d retained=%d source=%d",
            request.request_id,
            plan.removed_windows,
            plan.removed_tokens,
            request.num_prompt_tokens,
            source_block_id,
        )
        duplex["history_trim"] = {
            **copy_plan,
            "source_block_id": source_block_id,
            "block_size": block_size,
            "prefix_tokens": prefix_tokens,
            "trimmed_tokens": request._duplex_trimmed_tokens,
        }
        # If the update borrowed the previous session buffer, publish the copied
        # buffer on this update so the newly admitted MRv2 request sees the marker.
        if getattr(update, "model_intermediate_buffer", None) is not model_buffer:
            update.model_intermediate_buffer = model_buffer

        fields = parse_duplex_resource_request_id(request.request_id)
        session_id = str(duplex.get("session_id") or (fields.session_id if fields is not None else request.request_id))
        self._pending_blocks[request.request_id] = (block_pool, held, session_id)
        return None

    def release_session(self, session_id: str) -> None:
        self._release_session_pending(session_id)

    def superseded_by(self, request: Any, live: Mapping[str, Any]) -> list[str]:
        del request, live
        return []

    def prepare_admission(self, request: Any, max_prompt_len: int) -> int | None:
        del request, max_prompt_len
        return None

    def observe_progress(self, request: Any) -> None:
        # observe_progress runs only after the worker has completed the dispatch
        # that consumed this request's re-anchor marker. The source pages are
        # therefore safe to return to the allocator here, not at the next append.
        self._release_pending(request.request_id)

    def before_finish(self, requests: Mapping[str, Any], request_ids: Iterable[str], *, aborted: bool) -> None:
        del requests, aborted
        for request_id in request_ids:
            self._release_pending(request_id)

    def before_book(self, requests: Mapping[str, Any], output: Any) -> None:
        del requests, output

    def on_schedule(self, requests: Mapping[str, Any], output: Any) -> list[WindowOperation]:
        del requests, output
        return []


def compact_output_history(state: Any, marker: torch.Tensor) -> None:
    """在新窗口的第一批行进入前，同步裁剪输出端持有的三个历史副本。"""
    prefix, total_rows, total_windows = marker.tolist()
    history = state.mm_accumulated
    previous = history.get("duplex_trimmed_tokens")
    base = history.get("duplex_history_window_base")
    rows = total_rows - (int(previous.item()) if previous is not None else 0)
    windows = total_windows - (int(base.item()) if base is not None else 0)
    if rows == windows == 0:
        return
    if rows <= 0 or windows <= 0 or prefix < 0:
        raise ValueError("Invalid Qwen3-Omni-Duplex history trim marker")
    detok = state.detokenizer
    prompt = state.prompt_token_ids
    if detok is None or prompt is None or getattr(detok, "stop", ()) or getattr(detok, "min_tokens", 0):
        raise ValueError("Qwen3-Omni-Duplex trim requires token history without stop strings or min_tokens")
    prompt_cut = trimmed_prompt_tokens(prompt, prefix_tokens=prefix, windows=windows)
    # unit_end 既是输出的终止符，也是下一窗 prompt 的首行，KV 中只计一次。
    ids = detok.output_token_ids
    output_cut = 0
    closed = 0
    for output_cut, token_id in enumerate(ids, start=1):
        if token_id == DUPLEX_TOKENS.unit_end:
            closed += 1
            if closed == windows:
                break
    else:
        output_cut = 0
    if prefix + prompt_cut > len(prompt) or not output_cut or closed != windows:
        raise ValueError("Qwen3-Omni-Duplex trim exceeds prompt or output token history")
    compacted = {}
    for key, value in history.tensors.items():
        if key in ("embed.tts_bos", "embed.tts_eos", "embed.tts_pad"):
            latest = value[-1] if isinstance(value, list) else value
            compacted[key] = latest[-1:].clone()
        elif key == "latent" or key.startswith("hidden_states.layer_"):
            layer = torch.cat(value, dim=0) if isinstance(value, list) else value
            if layer.shape[0] < prefix + rows:
                raise ValueError("Qwen3-Omni-Duplex trim exceeds accumulated Thinker rows")
            compacted[key] = torch.cat((layer[:prefix], layer[prefix + rows :]), dim=0)
    history.tensors.update(compacted)
    state.prompt_token_ids = prompt[:prefix] + prompt[prefix + prompt_cut :]
    state.prompt_len = len(state.prompt_token_ids)
    start = getattr(detok, "prompt_len", 0)
    del detok.token_ids[start : start + output_cut]
    state.sent_tokens_offset = max(0, state.sent_tokens_offset - output_cut)
    history.metadata["duplex_trimmed_tokens"] = marker[1:2]
    history.metadata["duplex_trimmed_windows"] = marker[2:3]
    history.metadata["duplex_history_window_base"] = marker[2:3]
    logger.info(
        "Qwen duplex output trim request=%s removed=%d layers=%d retained_prompt=%d retained_output=%d",
        state.request_id,
        rows,
        len(compacted),
        state.prompt_len,
        len(detok.output_token_ids),
    )
