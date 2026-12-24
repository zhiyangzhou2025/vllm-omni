# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Adventists.ai and the DuplexJev authors
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, WhisperFeatureExtractor
from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.model_loader import DefaultModelLoader
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
from vllm.model_executor.models.ultravox import (
    _AUDIO_PLACEHOLDER_OVERRIDE,
    UltravoxDummyInputsBuilder,
    UltravoxFeedForwardProjector,
    UltravoxModel,
    UltravoxMultiModalProcessor,
    UltravoxProcessingInfo,
    UltravoxTransformerProjector,
)
from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY

from .modeling_qwen3_asr_encoder import Qwen3ASREncoder, _get_feat_extract_output_lengths
from .processing import DuplexJevProcessor

_HYBRID_ARCH = "DuplexJevHybridForConditionalGeneration"


class DuplexJevAudioTower(Qwen3ASREncoder):
    """Adapt Qwen3-ASR's valid-frame output to Ultravox's padded chunk batches."""

    def forward(self, input_features, audio_lens=None):
        hidden = super().forward(input_features, audio_len=audio_lens).last_hidden_state
        # Ultravox concatenates the projected sub-batches along the batch axis.
        length = _get_feat_extract_output_lengths(input_features.shape[-1], self.n_window)
        if hidden.shape[1] < length:
            hidden = F.pad(hidden, (0, 0, 0, length - hidden.shape[1]))
        return hidden[:, :length]


@lru_cache(maxsize=8)
def _processor(model, revision, tokenizer, tokenizer_revision, trust_remote_code, stack_factor, ds, full, align, token):
    processor = DuplexJevProcessor(
        WhisperFeatureExtractor.from_pretrained(model, revision=revision),
        AutoTokenizer.from_pretrained(tokenizer, revision=tokenizer_revision, trust_remote_code=trust_remote_code),
        stack_factor=stack_factor,
        encoder_ds_factor=ds,
        full_length=full,
        align=align,
    )
    processor.audio_token_replacement = _AUDIO_PLACEHOLDER_OVERRIDE
    processor.audio_replacement_token_id = token
    return processor


class DuplexJevProcessingInfo(UltravoxProcessingInfo):
    def get_hf_processor(self, **kwargs):
        mc = self.ctx.model_config
        cfg = mc.hf_config
        return _processor(
            mc.model,
            mc.revision,
            mc.tokenizer,
            mc.tokenizer_revision,
            mc.trust_remote_code,
            cfg.stack_factor,
            cfg.audio_config.encoder_ds_factor,
            getattr(cfg, "audio_full_length", False),
            getattr(cfg, "audio_align", _HYBRID_ARCH not in (cfg.architectures or ())),
            cfg.audio_token_index,
        )


def _register_processor(cls):
    return MULTIMODAL_REGISTRY.register_processor(
        UltravoxMultiModalProcessor,
        info=DuplexJevProcessingInfo,
        dummy_inputs=UltravoxDummyInputsBuilder,
    )(cls)


@_register_processor
class DuplexJevForConditionalGeneration(UltravoxModel):
    supports_tower_connector_lora = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # UltravoxModel hard-codes a Whisper tower. Build the components here so
        # the parent still handles embeddings, forward, logits, and weight loading
        # without temporarily replacing a process-global class.
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.multi_modal_config = vllm_config.model_config.multimodal_config
        assert self.multi_modal_config is not None
        self.pad_audio_to_max_context = False
        self.configure_mm_token_handling(config.vocab_size, [config.audio_token_index])

        self.secondary_weights = [
            DefaultModelLoader.Source(model_or_path=model_id, revision=None, prefix=f"{name}.")
            for name, model_id in (("audio_tower", config.audio_model_id), ("language_model", config.text_model_id))
            if model_id is not None
        ]
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = DuplexJevAudioTower(config.audio_config)
            projector_prefix = maybe_prefix(prefix, "multi_modal_projector")
            if config.num_projector_layers > 0:
                self.multi_modal_projector = UltravoxTransformerProjector(vllm_config, prefix=projector_prefix)
            else:
                self.multi_modal_projector = UltravoxFeedForwardProjector(
                    config, quant_config=vllm_config.quant_config, prefix=projector_prefix
                )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.wrapped_model_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors


@_register_processor
class DuplexJevHybridForConditionalGeneration(DuplexJevForConditionalGeneration, IsHybrid, SupportsMRoPE):
    """DuplexJev on a Qwen3.5 gated-delta-net backbone."""

    def get_mrope_input_positions(self, input_tokens, mm_features):
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        cache = vllm_config.cache_config
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype, cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        config = vllm_config.model_config.hf_text_config
        spec = vllm_config.speculative_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            spec.num_speculative_tokens if spec else 0,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
