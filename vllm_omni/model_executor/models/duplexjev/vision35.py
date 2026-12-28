# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Adventists.ai and the DuplexJev authors
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""DuplexJev-27B + Qwen3.5 vision encoder: speech and images in one request.

Analogous to the official ``duplexjev_vllm/vision35_model.py`` shipped with the
Sophon-Realtime-v2-29B model package.  The language model and audio path come
from the DuplexJev-27B weights; the vision encoder and merger are the
Qwen3.5 base model's (unchanged).

Checkpoint layout (after vision/ overlay applied to thinker/):
  - DuplexJev-27B safetensors shards      (language model + audio tower prefix)
  - visual.safetensors                    (model.visual.*)
  - audio/config.json                     (UltravoxConfig for audio tower)
  - audio/preprocessor_config.json        (WhisperFeatureExtractor)
  - audio/model.safetensors               (audio_tower.* + multi_modal_projector.*)

Prompt: use ``<|audio|>`` where the speech goes, ``image_url`` content parts
where pictures go, exactly as in ``DuplexJevVisionForConditionalGeneration``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, WhisperFeatureExtractor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models import qwen3_5 as Q35
from vllm.model_executor.models import ultravox as U
from vllm.model_executor.models import qwen3_vl as Q3VL
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

from .model import DuplexJevAudioTower
from .processing import DuplexJevProcessor

# ---------------------------------------------------------------------------
# Constants (mirror vision_model.py)
# ---------------------------------------------------------------------------

AUDIO_TOKEN = "<|audio|>"
_AUDIO_KEYS = ("audio_features", "audio_embeds", "audio_lens", "audio_token_len", "audio_num_chunks")
_SR = 16_000
_CHUNK_S = 30           # Qwen3-ASR context per chunk (3 000 mel frames)
_MAX_AUDIO_CHUNKS = 4   # longest clip budgeted for dummy-input profiling (120 s)

_AUDIO_WEIGHT_PREFIX = ("audio_tower.", "multi_modal_projector.")


# ---------------------------------------------------------------------------
# Audio config helpers (read from audio/ subdir, never from top-level config)
# ---------------------------------------------------------------------------

def _audio_file(model: str, revision: str | None, name: str) -> str:
    if os.path.isdir(model):
        return os.path.join(model, "audio", name)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    return hf_hub_download(model, f"audio/{name}", revision=revision)


@lru_cache(maxsize=4)
def _audio_cfg(model: str, revision: str | None):
    # Importing the duplexjev model module registers Qwen3ASREncoderConfig with
    # transformers AutoConfig, so UltravoxConfig can resolve the nested audio_config.
    from vllm.transformers_utils.configs.ultravox import UltravoxConfig  # noqa: PLC0415

    from .model import DuplexJevAudioTower  # noqa: F401,PLC0415  (import = config registration)
    from .modeling_qwen3_asr_encoder import Qwen3ASREncoder  # noqa: F401,PLC0415

    c = json.load(open(_audio_file(model, revision, "config.json")))
    c.pop("architectures", None)
    c.update(text_model_id=None, audio_model_id=None)
    cfg = UltravoxConfig(**c)
    if isinstance(getattr(cfg, "audio_config", None), dict):
        from vllm_omni.transformers_utils.configs.duplexjev import Qwen3ASREncoderConfig  # noqa: PLC0415

        cfg.audio_config = Qwen3ASREncoderConfig(**{
            k: v for k, v in dict(cfg.audio_config).items() if not k.startswith("_")
        })
    return cfg


@lru_cache(maxsize=4)
def _audio_processor(model: str, revision: str | None, stack_factor: int,
                     full: bool, align: bool) -> DuplexJevProcessor:
    fe = WhisperFeatureExtractor.from_pretrained(
        os.path.dirname(_audio_file(model, revision, "preprocessor_config.json"))
    )
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    return DuplexJevProcessor(
        fe, tok,
        stack_factor=stack_factor,
        encoder_ds_factor=8,
        full_length=full,
        align=align,
    )


def _tokens_per_chunk(stack_factor: int) -> int:
    return -(-_CHUNK_S * 100 // (8 * stack_factor))


# ---------------------------------------------------------------------------
# Processing info (Qwen3.5 vision + DuplexJev audio)
# ---------------------------------------------------------------------------

class DuplexJevVision35ProcessingInfo(Q35.Qwen3_5ProcessingInfo):
    def _mc(self):
        return self.ctx.model_config

    def get_audio_config(self):
        return _audio_cfg(self._mc().model, self._mc().revision)

    def get_audio_processor(self) -> DuplexJevProcessor:
        c = self.get_audio_config()
        return _audio_processor(
            self._mc().model, self._mc().revision,
            int(c.stack_factor),
            bool(getattr(c, "audio_full_length", True)),
            bool(getattr(c, "audio_align", False)),
        )

    def get_audio_token_id(self) -> int:
        return int(self.get_tokenizer().convert_tokens_to_ids(AUDIO_TOKEN))

    def get_data_parser(self):
        return Q3VL.Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
            target_sr=_SR,
            target_channels=1,
        )

    def get_supported_mm_limits(self) -> dict[str, int | None]:
        d = dict(super().get_supported_mm_limits())
        d["audio"] = None
        return d

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: dict[str, int]) -> dict[str, int]:
        d = dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
        d["audio"] = _MAX_AUDIO_CHUNKS * _tokens_per_chunk(int(self.get_audio_config().stack_factor))
        return d


# ---------------------------------------------------------------------------
# Dummy inputs builder (Qwen3.5 vision + DuplexJev audio)
# ---------------------------------------------------------------------------

class DuplexJevVision35DummyInputsBuilder(Q3VL.Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: dict[str, int]) -> str:
        return AUDIO_TOKEN * mm_counts.get("audio", 0) + super().get_dummy_text(mm_counts)

    def get_dummy_mm_data(self, seq_len: int, mm_counts: dict[str, int], mm_options: dict) -> dict:
        vis = {k: v for k, v in mm_counts.items() if k != "audio"}
        d = dict(super().get_dummy_mm_data(seq_len, vis, mm_options))
        n = mm_counts.get("audio", 0)
        if n:
            d["audio"] = self._get_dummy_audios(
                length=_SR * _CHUNK_S * _MAX_AUDIO_CHUNKS,
                num_audios=n,
                overrides=mm_options.get("audio"),
            )
        return d


# ---------------------------------------------------------------------------
# MultiModal processor (Qwen3.5 vision + DuplexJev audio)
# ---------------------------------------------------------------------------

class DuplexJevVision35MultiModalProcessor(Q3VL.Qwen3VLMultiModalProcessor):
    """Extend Qwen3.5's processor with DuplexJev's audio path."""

    def _apply_hf_processor_main(
        self,
        mm_items: Any,
        hf_kwargs: dict[str, Any],
    ):
        from transformers.feature_extraction_utils import BatchFeature as HFBatchFeature  # noqa: PLC0415
        counts = mm_items.get_all_counts()
        vis_keys = {k for k, c in counts.items() if k != "audio" and c > 0}
        # Vision path (images / video) through parent
        out = (
            super()._apply_hf_processor_main(mm_items.select(vis_keys), hf_kwargs)
            if vis_keys
            else HFBatchFeature({})
        )
        # Audio path: extract via _get_hf_mm_inputs then run DuplexJev processor
        if counts.get("audio", 0) > 0:
            hf_inputs = self._get_hf_mm_inputs(mm_items.select({"audio"}), hf_kwargs)
            hf_data = hf_inputs.hf_data  # dict with "audio" key
            audios = hf_data.get("audio") or hf_data.get("audios") or []
            if not isinstance(audios, (list, tuple)):
                audios = [audios]
            if audios:
                proc = self.info.get_audio_processor()  # type: ignore[attr-defined]
                x = proc(
                    audio=list(audios),
                    sampling_rate=_SR,
                    include_audio_num_chunks=True,
                    return_tensors="pt",
                )
                x["audio_features"] = x.pop("audio_values")
                x.pop("audio_batch_size", None)
                out.update(dict(x))
            out.update(hf_inputs.passthrough_data)
        return out

    def _get_mm_fields_config(
        self,
        hf_inputs: Any,
        hf_kwargs: dict[str, Any],
    ) -> dict[str, MultiModalFieldConfig]:
        d = dict(super()._get_mm_fields_config(hf_inputs, hf_kwargs))
        nch = hf_inputs.get("audio_num_chunks", torch.zeros(0, dtype=torch.long))
        d.update(
            audio_features=MultiModalFieldConfig.flat_from_sizes("audio", nch),
            audio_token_len=MultiModalFieldConfig.flat_from_sizes("audio", nch),
            audio_lens=MultiModalFieldConfig.flat_from_sizes("audio", nch, keep_on_cpu=True),
            audio_num_chunks=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            audio_embeds=MultiModalFieldConfig.batched("audio"),
        )
        return d

    def _get_prompt_updates(
        self,
        mm_items: Any,
        hf_kwargs: dict[str, Any],
        out_mm_kwargs: dict[str, Any],
    ) -> list[Any]:
        ups = list(super()._get_prompt_updates(mm_items, hf_kwargs, out_mm_kwargs))
        aid = self.info.get_audio_token_id()  # type: ignore[attr-defined]

        def repl(i: int) -> PromptUpdateDetails:
            n = int(out_mm_kwargs["audio"][i]["audio_token_len"].data.sum())
            return PromptUpdateDetails.select_token_id([aid] * n, aid)

        ups.append(PromptReplacement(modality="audio", target=[aid], replacement=repl))
        return ups


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

@MULTIMODAL_REGISTRY.register_processor(
    DuplexJevVision35MultiModalProcessor,
    info=DuplexJevVision35ProcessingInfo,
    dummy_inputs=DuplexJevVision35DummyInputsBuilder,
)
class DuplexJevVision35ForConditionalGeneration(Q35.Qwen3_5ForConditionalGeneration):
    """DuplexJev-27B with Qwen3.5 vision encoder: speech and images.

    Audio soft tokens take plain text positions in Qwen3.5's 3-D RoPE,
    exactly as in training.  Vision tokens follow Qwen3.5-VL conventions.
    """

    # Borrow Ultravox audio-embedding helpers unchanged
    _audio_features_to_embeddings = U.UltravoxModel._audio_features_to_embeddings
    _parse_and_validate_audio_input = U.UltravoxModel._parse_and_validate_audio_input
    _process_audio_input = U.UltravoxModel._process_audio_input

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_TOKEN
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        mc = vllm_config.model_config
        ucfg = _audio_cfg(mc.model, mc.revision)
        self.pad_audio_to_max_context = False
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = DuplexJevAudioTower(ucfg.audio_config)
            self.multi_modal_projector = U.UltravoxFeedForwardProjector(
                ucfg,
                quant_config=None,
                prefix=maybe_prefix(prefix, "multi_modal_projector"),
            )

    def get_mrope_input_positions(self, input_tokens, mm_features):
        # Audio soft tokens are ordinary text positions (plain sequence index),
        # so exclude them from the vision-aware MRoPE calculation.
        return super().get_mrope_input_positions(
            input_tokens, [f for f in mm_features if f.modality != "audio"]
        )

    def embed_multimodal(self, **kwargs: object):
        ak = {k: kwargs.pop(k) for k in _AUDIO_KEYS if k in kwargs}
        out = list(super().embed_multimodal(**kwargs) or ()) if kwargs else []
        a_in = self._parse_and_validate_audio_input(**ak) if ak else None
        if a_in is not None:
            embs = self._process_audio_input(a_in)
            if getattr(self, "use_deepstack", False):
                embs = [F.pad(e, (0, self.multiscale_dim)) for e in embs]
            out.extend(embs)
        return tuple(out)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load language + vision weights via parent; then audio tower from audio/model.safetensors."""

        # Intercept audio-tower weights from the shard stream so they do not go
        # through the vision-only parent loader, then load the dedicated audio
        # safetensors file for any that were absent from the shared shards.
        audio_weights: list[tuple[str, torch.Tensor]] = []

        def rest():
            for k, v in weights:
                if k.startswith(_AUDIO_WEIGHT_PREFIX):
                    audio_weights.append((k, v))
                else:
                    yield k, v

        loaded = set(super().load_weights(rest()))
        params = dict(self.named_parameters())

        # Apply any audio weights that came through the main shard stream.
        for k, v in audio_weights:
            if k in params:
                p = params[k]
                getattr(p, "weight_loader", default_weight_loader)(p, v)
                loaded.add(k)

        # Fall back to the dedicated audio/model.safetensors for anything still missing.
        still_missing = [k for k in params if k.startswith(_AUDIO_WEIGHT_PREFIX) and k not in loaded]
        if still_missing:
            audio_sd = load_file(_audio_file(
                self.model_config.model,
                self.model_config.revision,
                "model.safetensors",
            ))
            for k, v in audio_sd.items():
                if k not in params:
                    continue
                p = params[k]
                getattr(p, "weight_loader", default_weight_loader)(p, v)
                loaded.add(k)

        final_missing = [k for k in params if k.startswith(_AUDIO_WEIGHT_PREFIX) and k not in loaded]
        if final_missing:
            raise ValueError(
                f"DuplexJev audio weights missing from both shard stream and "
                f"audio/model.safetensors: {final_missing[:5]}"
            )
        return loaded
        for k, v in audio_sd.items():
            if k not in params:
                continue
            p = params[k]
            getattr(p, "weight_loader", default_weight_loader)(p, v)
            loaded.add(k)
        missing = [
            k for k in params
            if k.startswith(_AUDIO_WEIGHT_PREFIX) and k not in loaded
        ]
        if missing:
            raise ValueError(
                f"DuplexJev audio weights missing from audio/model.safetensors: {missing[:5]}"
            )
        return loaded
