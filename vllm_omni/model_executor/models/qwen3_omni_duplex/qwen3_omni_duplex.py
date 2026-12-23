# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Window-protocol execution for Qwen3-Omni-Duplex.

The checkpoint's three stages share one model class, so this subclass serves
every stage that speaks the duplex window protocol: the Thinker writes the
window rows and constrains its own sampling to the protocol, and the Talker
reads those rows back and is held to one window's worth of codec frames.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
    Qwen3OmniMoeForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.artifact import read_user_signal
from vllm_omni.model_executor.models.qwen3_omni_duplex.audio_window import (
    AUDIO_WINDOW_PROMPT_TOKENS,
    audio_window_from_duplex,
    extract_audio_features,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.sampling import (
    CONTROL_LOGIT_BIAS_KEY,
    Stage0Windows,
    ThinkerProtocolError,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.talker_row import (
    BOOTSTRAP_ROWS,
    audio_row_mask,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.mrv2_sampler import (
    Qwen3OmniDuplexTalkerSampler,
    Qwen3OmniDuplexThinkerSampler,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import (
    CLONE_SPEAKER_ID,
    CLONE_SPEAKER_NAME,
    DUPLEX_TOKEN_IDS,
)

logger = init_logger(__name__)

# Stands in for every text token when asking a window what its phase allows.
# Any id outside the protocol set works; the window never reads its value.
_TEXT_PROBE_TOKEN_ID = 0
# The Talker's code predictor packs the checkpoint's separate q/k/v and gate/up
# tensors into fused projections, buffering the shards for the length of one
# call. Its subtree under the checkpoint's own naming.
_CODE_PREDICTOR_PREFIX = "talker.code_predictor."

# The stage input processor ships the Thinker's rows as lists, and names the
# dtype each list rebuilds as under this key of the Talker's payload.
_TRANSPORT_DTYPES_KEY = "duplex_transport_dtypes"
# The processor numbers the windows of one turn, and records under this key the
# last one whose text the Talker already queued.
_WINDOW_KEY = "duplex_talker_window"
_APPENDED_KEY = "duplex_talker_appended"


class Qwen3OmniDuplexForConditionalGeneration(Qwen3OmniMoeForConditionalGeneration):
    """Qwen3-Omni runtime that holds both stages to the duplex window."""

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._wire_stage_hooks()

    def _wire_stage_hooks(self) -> None:
        """Register the model-specific MRv2 protocol hooks by stage."""

        self._duplex_sampling_payloads: dict[str, Mapping[str, Any]] = {}
        if self.model_stage == "thinker":
            self._stage0_windows = Stage0Windows(read_user_signal(self.vllm_config.model_config.model))
            self.has_preprocess = True
            self.set_custom_preprocess(self.thinker_preprocess)
            self.mrv2_custom_sampler = self._make_thinker_sampler
        elif self.model_stage == "talker":
            self.mrv2_custom_sampler = self._make_talker_sampler
        self.on_requests_finished = self._finish_duplex_requests

    def create_omni_model_state(self, vllm_config: Any, encoder_cache: Any, device: torch.device) -> Any:
        if self.model_stage == "talker":
            from vllm_omni.model_executor.models.qwen3_omni_duplex.mrv2_state import Qwen3OmniDuplexTalkerState

            return Qwen3OmniDuplexTalkerState(vllm_config, self, encoder_cache, device)
        return super().create_omni_model_state(vllm_config, encoder_cache, device)

    def apply_duplex_kv_reanchor(self, runner: Any, scheduler_output: Any = None) -> None:
        """Copy a trimmed prompt's retained KV tail and restore absolute MRoPE positions."""
        if self.model_stage != "thinker" or scheduler_output is None:
            return

        req_states = getattr(runner, "req_states", None)
        req_id_to_index = getattr(req_states, "req_id_to_index", {})
        model_state = getattr(runner, "model_state", None)
        rope_state = getattr(model_state, "rope_state", None)
        for new_request in getattr(scheduler_output, "scheduled_new_reqs", ()):
            req_id = new_request.req_id
            model_buffer = getattr(new_request, "model_intermediate_buffer", None)
            duplex = model_buffer.get("duplex") if isinstance(model_buffer, dict) else None
            trim = duplex.get("history_trim") if isinstance(duplex, dict) else None
            if not isinstance(trim, dict):
                continue

            req_index = req_id_to_index.get(req_id)
            if req_index is None or rope_state is None:
                raise ValueError(f"Qwen3-Omni-Duplex history trim lost request slot for {req_id}")
            prompt_len = len(new_request.prefill_token_ids)
            prefix_tokens = int(trim["prefix_tokens"])
            cumulative_trim = int(trim["trimmed_tokens"])
            if not 0 <= prefix_tokens < prompt_len or cumulative_trim < 0:
                raise ValueError("Qwen3-Omni-Duplex history trim has invalid MRoPE bounds")

            if "source_block_id" in trim:
                block_size = int(trim["block_size"])
                source = int(trim["source_block_id"])
                caches = list(getattr(runner, "kv_caches", ()) or ())
                if not caches or any(cache.ndim != 4 or cache.shape[2] != block_size for cache in caches):
                    raise ValueError("Qwen3-Omni-Duplex history trim requires uniform full-attention KV pages")
                repacked = "repack_shift" in trim
                if repacked:
                    source_blocks = trim.pop("repack_source_blocks")
                    target_blocks = trim.pop("repack_target_blocks")
                    shift = int(trim.pop("repack_shift"))
                    rows = int(trim.pop("repack_rows"))
                    device = caches[0].device
                    target_rows = torch.arange(prefix_tokens, rows, device=device)
                    source_rows = target_rows + shift
                    src_page = torch.tensor(source_blocks, device=device)[source_rows // block_size]
                    dst_page = torch.tensor(target_blocks, device=device)[target_rows // block_size]
                    src_row, dst_row = source_rows % block_size, target_rows % block_size
                    for cache in caches:
                        # Advanced indexing gathers a distinct tensor, so this
                        # remains safe when source and destination pages overlap.
                        cache[dst_page, :, dst_row, :] = cache[src_page, :, src_row, :]
                else:
                    target = int(trim.pop("prefix_block_id"))
                    for cache in caches:
                        cache[target, :, prefix_tokens:block_size, :].copy_(
                            cache[source, :, prefix_tokens:block_size, :]
                        )

            # MRv2 stores staged MRoPE positions and the decode delta in
            # RopeState, not on a per-request object. Shift the compacted prompt
            # back to its original absolute positions before its first forward.
            positions = rope_state.read_prefill_positions(req_index, prompt_len).clone()
            positions[:, prefix_tokens:] += cumulative_trim
            delta = rope_state.get_prefill_delta(req_index) + cumulative_trim
            rope_state.update_prefill_positions(req_index, positions, delta)
            # `update_prefill_positions` stages the decode delta in UVA-backed
            # host memory; publish it before the attention kernel reads RoPE state.
            rope_state.apply_staged_writes()
            if "source_block_id" in trim:
                logger.info(
                    "Qwen duplex reanchor request=%s source=%d caches=%d prefix=%d delta=%d repacked=%d",
                    req_id,
                    trim.pop("source_block_id"),
                    len(caches),
                    prefix_tokens,
                    delta,
                    repacked,
                )

    def _make_thinker_sampler(self, sampler: Any) -> tuple[Qwen3OmniDuplexThinkerSampler, None]:
        return Qwen3OmniDuplexThinkerSampler(sampler, self), None

    def _make_talker_sampler(self, sampler: Any) -> tuple[Qwen3OmniDuplexTalkerSampler, None]:
        return Qwen3OmniDuplexTalkerSampler(sampler, self), None

    def _finish_duplex_requests(self, request_ids: set[str]) -> None:
        for request_id in request_ids:
            self._duplex_sampling_payloads.pop(request_id, None)
            if self.model_stage == "thinker":
                self._stage0_windows.discard(request_id)
        if self.model_stage == "talker":
            from vllm_omni.model_executor.stage_input_processors.qwen3_omni_duplex import discard_turn_context

            for request_id in request_ids:
                discard_turn_context(request_id)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Stream the checkpoint with the code predictor's subtree kept whole.

        The code predictor's loader buffers the checkpoint's separate q/k/v and
        gate/up tensors and fuses them at the end of the call that delivered
        them, refusing to return while a fused projection is still incomplete.
        It therefore has to see its whole subtree in one call, and vLLM's weight
        loader gives a child one call per *adjacent* run of the stream while the
        stream itself arrives one shard file at a time rather than in the
        index's order. This checkpoint splits the subtree across two shard
        files, cutting layer 3 between its q/k/v and its gate/up shards, so the
        order it arrives in has to be repaired before the parent routes it.
        """
        return super().load_weights(_code_predictor_last(weights))

    def thinker_preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **info: object,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """将系统音频和实时窗口写入当前调度片段。"""

        duplex = info.get("duplex")
        if not isinstance(duplex, Mapping) or duplex.get("data_plane") is not True:
            embeds = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
            return input_ids, embeds, {}

        req_id = info.get("req_id")
        payload = duplex.get("payload")
        if isinstance(req_id, str) and isinstance(payload, Mapping):
            self._duplex_sampling_payloads[req_id] = payload
        prompt_len = _optional_int(info.get("_omni_prompt_len"), info.get("duplex_prompt_len"))
        token_offset = _optional_int(info.get("_omni_num_computed_tokens"), info.get("duplex_token_offset")) or 0
        span_length = int(input_ids.shape[0])
        # Decode steps carry one already-sampled token. Only a prefill span can
        # hold the audio window.
        if prompt_len is not None and token_offset >= prompt_len:
            embeds = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
            return input_ids, embeds, {}
        span_end = token_offset + span_length
        system_audio = duplex.get("system_audio_features", ())
        overlaps = [item for item in system_audio if item[0] < span_end and token_offset < item[1]]
        window = _window_overlap(prompt_len, token_offset, span_length)
        embeds = input_embeds if input_embeds is not None else self.embed_input_ids(input_ids)
        if window is None and not overlaps:
            return input_ids, embeds, {}

        if input_embeds is not None:
            embeds = embeds.clone() if int(embeds.shape[0]) == span_length else self.embed_input_ids(input_ids)
        updates: dict[str, object] = {}
        cache_key = "_duplex_partial_system_audio"
        cached = info.get(cache_key)
        if cached is not None and overlaps:
            updates[cache_key] = None
        for start, stop, features, feature_length in overlaps:
            if isinstance(cached, tuple) and cached[0] == start:
                encoded = cached[1]
            else:
                tensor = torch.frombuffer(bytearray(features), dtype=torch.float32).reshape(-1, feature_length)
                encoded = self._encode_audio_features(tensor, feature_length)
            if encoded.shape != (stop - start, embeds.shape[-1]):
                raise ValueError("Qwen3-Omni-Duplex system audio does not match its reserved embedding rows")
            left, right = max(start, token_offset), min(stop, span_end)
            embeds[left - token_offset : right - token_offset] = encoded[left - start : right - start]
            if stop > span_end:
                # 只有跨越本片段末尾的音频需要在该请求的 worker buffer 中暂存。
                updates[cache_key] = (start, encoded.detach())

        if window is None:
            return input_ids, embeds, updates
        destination, source = window
        audio = audio_window_from_duplex(
            duplex,
            embed_tokens=self._embed_boundary_tokens,
            extract_features=self._extract_audio_features,
            encode_audio=self._encode_audio_features,
            device=input_ids.device,
        )
        ids = input_ids.clone()
        ids[destination] = audio.input_ids[source]
        embeds[destination] = audio.embeddings[source]
        return ids, embeds, updates

    def _embed_boundary_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.thinker.embed_input_ids(token_ids)

    def _extract_audio_features(self, samples: Any, sample_rate_hz: int) -> tuple[torch.Tensor, int]:
        return extract_audio_features(self._duplex_feature_extractor(), samples, sample_rate_hz)

    def _encode_audio_features(self, features: torch.Tensor, feature_length: int) -> torch.Tensor:
        device = features.device
        if device.type == "cpu" and hasattr(self.thinker, "audio_tower"):
            device = next(self.thinker.audio_tower.parameters()).device
        features = features.to(device=device, dtype=torch.get_default_dtype())
        lengths = torch.tensor([feature_length], dtype=torch.long, device=device)
        encoded = self.thinker._process_audio_input(
            {
                "input_features": features,
                "audio_feature_lengths": lengths,
            }
        )
        if len(encoded) != 1:
            raise ValueError("Qwen3-Omni-Duplex audio window must encode as one item")
        return encoded[0]

    def _thinker_to_talker_prefill(
        self,
        thinker_embed: torch.Tensor,
        thinker_hidden: torch.Tensor,
        multimodal_mask: torch.Tensor | None,
        input_ids: torch.Tensor,
        thinker_result_ids: torch.Tensor,
        speaker_id: object,
        tts_bos_thinker: torch.Tensor | None = None,
        tts_eos_thinker: torch.Tensor | None = None,
        tts_pad_thinker: torch.Tensor | None = None,
        input_ids_cpu: torch.Tensor | None = None,
        thinker_result_ids_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Turn one window run into the Talker's prefill rows.

        The Thinker's prompt is the context, so the whole of it projects as one
        span. The parent instead splits the prompt on ``<|im_start|>``, drops the
        system segment and keeps only the last assistant one, because a turn-based
        prompt is a ChatML transcript. A window run is not: it is
        ``prefix, window_0, unit_end, window_1, ...`` with no role headers after
        the prefix, so a split on ``<|im_start|>`` would hand the Talker the
        prefix alone and throw every window away.

        Which rows carry acoustic content comes from the window layout rather
        than from ``audio_token_id``, which the parent keys on and a duplex
        window never contains.

        The Thinker's generated text becomes the turn's text steps: the first of
        them opens the bootstrap rows and the rest queue up for decode. Protocol
        tokens are dropped from that queue -- they pace the window, they are not
        speech. ``<|tts_eos|>`` is not appended here either: a non-final window
        would then end the turn's text early, so the final window's EOS is left
        to the decode path, which emits it once the queue runs dry.
        """

        prompt_ids = (input_ids_cpu if input_ids_cpu is not None else input_ids).reshape(-1)
        all_ids = (thinker_result_ids_cpu if thinker_result_ids_cpu is not None else thinker_result_ids).reshape(-1)
        acoustic_rows = audio_row_mask(prompt_ids)
        # System audio reserves the checkpoint's audio pad ID; live windows
        # instead reserve unit_start and need the positional mask above.
        acoustic_rows |= prompt_ids == self.thinker_config.audio_token_id
        if multimodal_mask is not None:
            acoustic_rows |= multimodal_mask.to(acoustic_rows.device)

        tts_bos_embed, _tts_eos_embed, tts_pad_embed = self._get_tts_embed(
            thinker_embed, tts_bos_thinker, tts_eos_thinker, tts_pad_thinker
        )
        context = self._get_talker_user_parts(
            0,
            int(prompt_ids.shape[0]),
            acoustic_rows,
            thinker_hidden,
            thinker_embed,
        )
        # _get_talker_user_parts clamps the span to the rows it was actually
        # given, so its own answer is the one the ids have to match.
        context_rows = int(context.shape[0])
        text_queue = self._duplex_text_queue(all_ids[context_rows:], thinker_embed[context_rows:])
        bootstrap_ids, bootstrap = self._duplex_bootstrap(speaker_id, text_queue, tts_bos_embed, tts_pad_embed)

        talker_embeds = torch.cat([context.to(bootstrap.device, bootstrap.dtype), bootstrap], dim=0)
        talker_ids = torch.cat(
            [thinker_result_ids.reshape(-1)[:context_rows].to(bootstrap_ids.device), bootstrap_ids],
            dim=0,
        )
        # The bootstrap already spent the first entry; decode consumes the rest.
        trailing = text_queue[1:] if int(text_queue.shape[0]) > 1 else None
        return talker_ids, talker_embeds, trailing

    def _get_text_spk_token_id(self, voice_type: str) -> int:
        """Resolve a turn's voice to its codec_embedding row, or refuse it.

        The parent answers a name the checkpoint does not declare with the
        default voice, which would serve a client that chose a speaker with
        somebody else's, and nothing later in the turn would say so.

        ``clone`` is a protocol constant, not a checkpoint row: the reference
        resolves it to ``CLONE_SPEAKER_ID`` whether or not ``speaker_id``
        declares it, so the turn opens on the frozen row the reference audio is
        meant to fill.
        """

        if voice_type == CLONE_SPEAKER_NAME:
            return CLONE_SPEAKER_ID
        if voice_type not in self.tts_text_spk_token_ids:
            raise ValueError(
                f"Unknown Qwen3-Omni-Duplex voice {voice_type!r}; "
                f"expected one of {tuple(sorted(self.tts_text_spk_token_ids))}"
            )
        return self.tts_text_spk_token_ids[voice_type]

    def _duplex_text_queue(self, generated_ids: torch.Tensor, generated_embed: torch.Tensor) -> torch.Tensor:
        """Project the Thinker's spoken rows, in order, into Talker text space."""

        ids = generated_ids.reshape(-1)
        rows = min(int(ids.shape[0]), int(generated_embed.shape[0]))
        ids = ids[:rows]
        protocol = torch.tensor(sorted(DUPLEX_TOKEN_IDS), dtype=ids.dtype, device=ids.device)
        spoken = torch.nonzero(~torch.isin(ids, protocol)).flatten()
        selected = generated_embed[:rows].index_select(0, spoken.to(generated_embed.device))
        return self.talker.text_projection(selected)

    def _duplex_bootstrap(
        self,
        speaker_id: object,
        text_queue: torch.Tensor,
        tts_bos_embed: torch.Tensor,
        tts_pad_embed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the rows a turn opens with: text channel plus codec channel.

        The parent spends nine rows here because it keeps the three
        ``<|im_start|>assistant\\n`` rows it split the prompt on. A window run has
        no such header, so only the six the codec channel needs are left.
        """

        codec_ids = torch.tensor(
            [
                self.talker_config.codec_nothink_id,
                self.talker_config.codec_think_bos_id,
                self.talker_config.codec_think_eos_id,
                speaker_id,
                self.talker_config.codec_pad_id,
                self.talker_config.codec_bos_id,
            ],
            dtype=torch.long,
            device=tts_pad_embed.device,
        )
        codec = self.talker.embed_input_ids(codec_ids).to(device=tts_pad_embed.device, dtype=tts_pad_embed.dtype)
        first_text = text_queue[:1] if int(text_queue.shape[0]) else torch.zeros_like(tts_bos_embed)
        text = torch.cat(
            [
                tts_pad_embed.expand(BOOTSTRAP_ROWS - 2, -1),
                tts_bos_embed,
                first_text.to(tts_bos_embed.device, tts_bos_embed.dtype),
            ],
            dim=0,
        )
        ids = torch.full(
            (BOOTSTRAP_ROWS,),
            fill_value=self.config.tts_pad_token_id,
            dtype=torch.long,
            device=codec.device,
        )
        return ids, text.to(codec.dtype) + codec

    def talker_preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **info: object,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """Use MRv2's native MTP cache for both decode and continuation."""

        dtypes = info.get(_TRANSPORT_DTYPES_KEY)
        if isinstance(dtypes, Mapping):
            for dotted, dtype_name in dtypes.items():
                top, key = str(dotted).split(".", 1)
                sub = info.get(top)
                if isinstance(sub, dict) and isinstance(sub.get(key), list):
                    sub[key] = torch.tensor(sub[key], dtype=getattr(torch, dtype_name))
        req_id = info.get("req_id")
        duplex = info.get("duplex")
        if isinstance(req_id, str) and isinstance(duplex, Mapping) and isinstance(payload := duplex.get("payload"), Mapping):
            self._duplex_sampling_payloads[req_id] = payload
        if self._is_continuation_step(input_ids, info):
            info = {**info, "_omni_is_prefill": False}
        meta = info.get("meta") if isinstance(info.get("meta"), Mapping) else {}
        if (
            isinstance(req_id, str)
            and info.get("_omni_is_prefill")
            and info.get("_omni_num_computed_tokens") == 0
            and meta.get("duplex_talker_turn_start") is True
        ):
            # Code2Wav 不应把上一轮的语音帧当作本轮的左上下文。
            from vllm_omni.model_executor.stage_input_processors.qwen3_omni_duplex import mark_turn_start

            mark_turn_start(req_id)
        return super().talker_preprocess(input_ids, input_embeds, **info)

    def _is_continuation_step(self, input_ids: torch.Tensor, info: Mapping[str, object]) -> bool:
        """A turn's later window: one placeholder token, and not the turn's first."""

        meta = info.get("meta") if isinstance(info.get("meta"), Mapping) else {}
        if meta.get("duplex_talker_turn_start") is True:
            return False
        span = int(input_ids.shape[0])
        computed = _optional_int(info.get("_omni_num_computed_tokens"), None)
        prompt_len = _optional_int(info.get("_omni_prompt_len"), None)
        return (
            meta.get(_WINDOW_KEY) is not None
            and bool(info.get("_omni_is_prefill"))
            and span == 1
            and prompt_len is not None
            and computed == prompt_len - 1
        )

    def talker_preprocess_decode(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        update_dict: dict[str, Any],
        payload: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Take each decode step's text from the queue the prefill built.

        The parent switches on ``async_chunk``: with it set, it reads the text
        from the upstream Thinker's live decode stream instead of
        ``hidden_states.trailing_text``. In a deployment that flag also selects
        the streamed Talker -> Code2Wav edge, which this topology uses. The duplex
        Talker heads its topology, so no live stream ever arrives, and the
        parent's fallback would hand the code predictor one EOS and then pad,
        dropping the Thinker's text. The window's whole text is already in the
        prefill's queue (``_thinker_to_talker_prefill``), so the queue is read
        whatever the flag says.
        """

        device, dtype = input_embeds.device, input_embeds.dtype
        pad = self.tts_pad_embed.to(device, dtype=dtype)
        hs = payload.get("hidden_states", {})
        queue = hs.get("trailing_text")
        queue = queue.to(device, dtype=dtype) if isinstance(queue, torch.Tensor) else None
        queue = self._append_window_text(queue, update_dict, payload, device, dtype)
        if queue is not None and queue.numel() > 0:
            text_step = queue[0:1, :]
            # An exhausted queue is stored empty. A stored pad row would sit in
            # front of the text the turn's next window appends.
            update_dict.setdefault("hidden_states", {})["trailing_text"] = queue[1:, :].detach()
        else:
            text_step = pad

        last = hs.get("last")
        hidden_size = self.talker_config.text_config.hidden_size
        if last is None:
            last_talker_hidden = torch.zeros((1, hidden_size), device=device, dtype=dtype)
        else:
            last_talker_hidden = last.to(device, dtype=dtype).reshape(*last.shape[-2:])
        return last_talker_hidden, text_step, update_dict

    def _append_window_text(
        self,
        queue: torch.Tensor | None,
        update_dict: dict[str, Any],
        payload: Mapping[str, Any],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Queue one window's text the first time the Talker decodes it.

        A window's text arrives with the window and is appended once. The final
        window of a turn also ends the text with ``<|tts_eos|>``.
        """

        meta = payload.get("meta") if isinstance(payload.get("meta"), Mapping) else {}
        window = meta.get(_WINDOW_KEY)
        if window is None or window == meta.get(_APPENDED_KEY):
            return queue
        duplex = payload.get("duplex") if isinstance(payload.get("duplex"), Mapping) else {}
        final = bool((duplex.get("payload") or {}).get("final_window"))
        addition = None
        if meta.get("duplex_talker_turn_start") is not True:
            ids = torch.as_tensor(payload["ids"]["duplex_talker_append"], dtype=torch.long, device=device)
            rows = payload["hidden_states"]["duplex_talker_append"].to(device)
            addition = self._duplex_text_queue(ids, rows).to(device, dtype=dtype)
        if final:
            eos = self.tts_eos_embed.to(device, dtype=dtype).reshape(1, -1)
            addition = eos if addition is None else torch.cat([addition, eos], 0)
        if addition is not None:
            queue = addition if queue is None or queue.numel() == 0 else torch.cat([queue, addition], 0)
        update_dict.setdefault("meta", {})[_APPENDED_KEY] = window
        return queue

    def prepare_duplex_sampling(self, logits: torch.Tensor, sampling_metadata: object, rows: object) -> None:
        """Mask every logit the current window phase does not allow.

        The runner calls this before ``sample`` and only for rows whose prompt
        carries a duplex payload. A window that has already closed has nothing
        to constrain: its request stops on the protocol token.
        """

        del sampling_metadata
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
            return
        if self.model_stage == "talker":
            self._mask_reserved_codec_ids(logits, rows)
            eos = int(self.talker_config.codec_eos_token_id)
            if 0 <= eos < logits.shape[1]:
                for row in rows:
                    payload = getattr(row, "payload", None)
                    if isinstance(payload, Mapping) and not payload.get("final_window"):
                        logits[row.row_idx, eos] = float("-inf")
            return
        if self.model_stage != "thinker":
            return
        for row in rows:
            row_idx = getattr(row, "row_idx", -1)
            if row_idx < 0 or row_idx >= logits.shape[0]:
                continue
            payload = getattr(row, "payload", None)
            payload = payload if isinstance(payload, dict) else {}
            window = self._stage0_windows.window_for(
                row.request_id,
                system2_result=payload.get("system2_result"),
                system2_launch_window=payload.get("system2_launch_window"),
                control_logit_bias=payload.get(CONTROL_LOGIT_BIAS_KEY),
            )
            if window.closed:
                continue
            _mask_illegal_logits(logits[row_idx], window)

    def _mask_reserved_codec_ids(self, logits: torch.Tensor, rows: object) -> None:
        """Keep every voice row out of the codec draw.

        ``talker.model.codec_embedding`` gives each built-in voice a row, and
        row ``CLONE_SPEAKER_ID`` is the zero row a cloned voice is written to.
        Those rows are speaker input the Talker conditions on, never a frame it
        may draw, so they are masked on every window rather than paced by it.
        A checkpoint that declares a row this codec head does not have leaves
        nothing to mask.
        """

        vocabulary = int(logits.shape[1])
        declared = getattr(self.talker_config, "speaker_id", None)
        reserved = {CLONE_SPEAKER_ID}
        if isinstance(declared, Mapping):
            reserved.update(
                value for value in declared.values() if isinstance(value, int) and not isinstance(value, bool)
            )
        reserved_ids = sorted(value for value in reserved if 0 <= value < vocabulary)
        if not reserved_ids:
            return
        for row in rows:
            row_idx = getattr(row, "row_idx", -1)
            if row_idx < 0 or row_idx >= logits.shape[0]:
                continue
            logits[row_idx, reserved_ids] = float("-inf")

    def _advance_windows(self, sampled: object, request_ids: object) -> None:
        """Move each window to the phase its sampled token produces.

        The sampled token is one column per request. A window that was not
        constrained this step, or that already closed, is left untouched.
        """

        if self.model_stage != "thinker" or not isinstance(sampled, torch.Tensor) or not sampled.ndim:
            return
        tokens = sampled.reshape(sampled.shape[0], -1) if sampled.ndim > 1 else sampled.unsqueeze(-1)
        for row_idx, request_id in enumerate(request_ids):
            if row_idx >= tokens.shape[0]:
                break
            token_id = int(tokens[row_idx, 0].item())
            if token_id < 0:
                continue
            window = self._stage0_windows._windows.get(request_id)
            if window is None or window.closed:
                continue
            try:
                window.observe(token_id)
            except ThinkerProtocolError:
                # An illegal token means the constraint was bypassed. Drop the
                # window so the next one starts clean instead of wedging here.
                self._stage0_windows._windows.pop(request_id, None)

    def _duplex_feature_extractor(self) -> Any:
        extractor = getattr(self, "_qwen3_omni_duplex_feature_extractor", None)
        if extractor is None:
            from vllm.transformers_utils.processor import cached_processor_from_config

            extractor = cached_processor_from_config(self.vllm_config.model_config).feature_extractor
            self._qwen3_omni_duplex_feature_extractor = extractor
        return extractor


def _code_predictor_last(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Move the code predictor's subtree to the end as one uninterrupted run."""
    held: list[tuple[str, torch.Tensor]] = []
    for name, weight in weights:
        if name.startswith(_CODE_PREDICTOR_PREFIX):
            held.append((name, weight))
            continue
        yield name, weight
    yield from held


def _optional_int(primary: object, fallback: object) -> int | None:
    value = primary if primary is not None else fallback
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _window_overlap(prompt_len: int | None, token_offset: int, span_length: int) -> tuple[slice, slice] | None:
    if prompt_len is None:
        return (slice(None), slice(None)) if span_length == AUDIO_WINDOW_PROMPT_TOKENS else None
    window_start = prompt_len - AUDIO_WINDOW_PROMPT_TOKENS
    left = max(token_offset, window_start)
    right = min(token_offset + span_length, prompt_len)
    if left >= right:
        return None
    return slice(left - token_offset, right - token_offset), slice(left - window_start, right - window_start)


def _mask_illegal_logits(row_logits: torch.Tensor, window: object) -> None:
    """Keep the row's legal logits and set every other one to ``-inf``."""

    vocab = int(row_logits.shape[-1])
    present = [token_id for token_id in DUPLEX_TOKEN_IDS if token_id < vocab]
    # Legality depends only on the phase. With zero input logits, the values
    # returned by the policy are the additive biases, not sampled GPU values.
    constrained = window.constrain(dict.fromkeys([*present, _TEXT_PROBE_TOKEN_ID], 0.0))
    if _TEXT_PROBE_TOKEN_ID in constrained:
        illegal = [token_id for token_id in present if token_id not in constrained]
        if illegal:
            row_logits[illegal] = float("-inf")
        for token_id in present:
            bias = constrained.get(token_id, 0.0)
            if bias:
                row_logits[token_id].add_(bias)
        return
    candidates = [token_id for token_id in constrained if token_id < vocab]
    values = row_logits[candidates]
    for i, token_id in enumerate(candidates):
        if bias := constrained[token_id]:
            values[i].add_(bias)
    drawable = torch.isfinite(values).any()
    message = f"no drawable token left among {sorted(candidates)}"
    if row_logits.is_cuda:
        torch._assert_async(drawable, message)
    elif not bool(drawable):
        raise ThinkerProtocolError(message)
    row_logits.fill_(float("-inf"))
    row_logits[candidates] = values
