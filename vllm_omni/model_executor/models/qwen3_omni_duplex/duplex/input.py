# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""系统提示词的音频处理与 0.48 秒实时 PCM 缓冲。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias
from urllib.parse import urlsplit

import numpy as np
import pybase64 as base64
import torch
from numpy.typing import NDArray
from vllm import envs
from vllm.multimodal.media import MediaConnector
from vllm.multimodal.media.audio import AudioMediaIO

from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, PcmAppendBuffer, PcmAppendReservation
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import INPUT_SAMPLE_RATE_HZ, INPUT_SAMPLES_PER_UNIT
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import DUPLEX_TOKEN_IDS

SYSTEM_ITEMS_KEY = "system_items"
_MAX_SYSTEM_ITEMS = 16
_MAX_SYSTEM_INPUT_CHARS = 8 * 1024 * 1024
_MAX_SYSTEM_AUDIO_SAMPLES = 30 * INPUT_SAMPLE_RATE_HZ
SystemItem: TypeAlias = str | NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SystemAudioFeatures:
    start: int
    stop: int
    features: torch.Tensor = field(repr=False)
    feature_length: int


@dataclass(frozen=True, slots=True)
class SystemPrefix:
    token_ids: tuple[int, ...]
    audio: tuple[SystemAudioFeatures, ...]


def build_system_prefix(
    items: Sequence[SystemItem],
    *,
    encode_text: Callable[[str], Sequence[int]],
    special_ids: Collection[int],
    extract_features: Callable[[NDArray[np.float32], int], tuple[torch.Tensor, int]],
    audio_tokens: tuple[int, int, int],
    max_tokens: int,
) -> SystemPrefix:
    from vllm.model_executor.models.qwen3_omni_moe_thinker import _get_feat_extract_output_lengths

    start_id, pad_id, end_id = audio_tokens
    blocked_ids = set(special_ids) | DUPLEX_TOKEN_IDS | set(audio_tokens)
    ids = list(encode_text("<|im_start|>system\n"))
    footer = tuple(encode_text("<|im_end|>\n"))
    audio: list[SystemAudioFeatures] = []

    def check_budget(rows: int, index: int | None = None) -> None:
        if len(ids) + rows + len(footer) > max_tokens:
            raise _system_item_error("system prefix exceeds the token budget", index)

    check_budget(0)
    for index, item in enumerate(items):
        if isinstance(item, str):
            text_ids = encode_text(item)
            if not blocked_ids.isdisjoint(text_ids):
                raise _system_item_error("text contains a reserved token", index)
            check_budget(len(text_ids), index)
            ids.extend(text_ids)
            continue
        features, feature_length = extract_features(item, INPUT_SAMPLE_RATE_HZ)
        rows = int(_get_feat_extract_output_lengths(torch.tensor([feature_length])).item())
        if rows <= 0:
            raise _system_item_error("audio is too short to produce model features", index)
        check_budget(rows + 2, index)
        start = len(ids) + 1
        ids.extend((start_id, *([pad_id] * rows), end_id))
        audio.append(SystemAudioFeatures(start, start + rows, features, feature_length))
    ids.extend(footer)
    return SystemPrefix(tuple(ids), tuple(audio))


def _system_item_error(message: str, index: int | None = None) -> DuplexRuntimeConfigError:
    field = SYSTEM_ITEMS_KEY if index is None else f"{SYSTEM_ITEMS_KEY}[{index}]"
    return DuplexRuntimeConfigError(f"{field}: {message}", code="invalid_system_items")


async def load_system_items(raw: object, *, model_config: object) -> list[SystemItem]:
    if not isinstance(raw, list) or len(raw) > _MAX_SYSTEM_ITEMS:
        raise _system_item_error(f"expected a list of at most {_MAX_SYSTEM_ITEMS} items")
    sources: list[tuple[str, str, str]] = []
    for index, part in enumerate(raw):
        if not isinstance(part, Mapping):
            raise _system_item_error("expected a content item", index)
        kind = part.get("type")
        if kind == "text" and isinstance(text := part.get("text"), str):
            sources.append(("text", text, ""))
        elif kind == "input_audio" and isinstance(audio := part.get("input_audio"), Mapping):
            data, fmt = audio.get("data"), audio.get("format")
            if not isinstance(data, str) or not data or not isinstance(fmt, str) or fmt not in ("wav", "mp3"):
                raise _system_item_error("input_audio needs base64 data and format wav or mp3", index)
            sources.append(("inline", data, fmt))
        elif kind == "audio_url" and isinstance(audio := part.get("audio_url"), Mapping):
            url = audio.get("url")
            if not isinstance(url, str) or not url:
                raise _system_item_error("audio_url needs a data or HTTP(S) URL", index)
            sources.append(("url", url, ""))
        else:
            raise _system_item_error("expected text, input_audio or audio_url", index)
    if sum(len(value) for _, value, _ in sources) > _MAX_SYSTEM_INPUT_CHARS:
        raise _system_item_error("combined input exceeds 8 Mi characters")

    domains = getattr(model_config, "allowed_media_domains", None)
    media_io_kwargs = getattr(model_config, "media_io_kwargs", None) or {}
    connector = MediaConnector(allowed_media_domains=domains, media_io_kwargs=media_io_kwargs)
    audio_io = AudioMediaIO(**media_io_kwargs.get("audio", {}))
    items: list[SystemItem] = []
    remaining = _MAX_SYSTEM_AUDIO_SAMPLES
    for index, (kind, value, fmt) in enumerate(sources):
        if kind == "text":
            items.append(value)
            continue
        if kind == "url":
            try:
                scheme = urlsplit(value).scheme
            except ValueError:
                raise _system_item_error("invalid audio URL", index) from None
            if scheme not in {"data", "https", "http"}:
                raise _system_item_error("audio_url needs a data or HTTP(S) URL", index)
            if scheme != "data" and (not domains or envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS):
                raise _system_item_error("remote audio requires allowed_media_domains and disabled redirects", index)
        try:
            if kind == "inline":
                waveform, rate = await asyncio.to_thread(audio_io.load_base64, f"audio/{fmt}", value)
            else:
                waveform, rate = await connector.fetch_audio_async(value)
        except Exception:
            # 上游异常可能包含调用方的完整 URL 或音频数据。
            raise _system_item_error("unable to load audio", index) from None
        waveform = await asyncio.to_thread(_normalize_system_audio, waveform, rate, remaining, index)
        remaining -= waveform.size
        items.append(waveform)
    return items


def _normalize_system_audio(
    waveform: NDArray[np.float32], rate: int | float, remaining: int, index: int
) -> NDArray[np.float32]:
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise _system_item_error("expected nonempty, finite mono audio", index)
    if not np.isfinite(rate) or not 1 <= rate <= 192_000 or int(rate) != rate:
        raise _system_item_error("invalid audio sample rate (expected 1–192000 Hz)", index)
    rate = int(rate)
    if waveform.size * INPUT_SAMPLE_RATE_HZ > remaining * rate:
        raise _system_item_error("combined audio exceeds 30 seconds", index)
    if rate != INPUT_SAMPLE_RATE_HZ:
        from scipy.signal import resample_poly

        # 多相滤波器的系数数量只随约分后的最大速率增长。
        waveform = resample_poly(waveform, INPUT_SAMPLE_RATE_HZ, rate)
    if waveform.size > remaining:
        raise _system_item_error("combined audio exceeds 30 seconds", index)
    return waveform


_BYTES_PER_SAMPLE = 4
WINDOW_BYTES = INPUT_SAMPLES_PER_UNIT * _BYTES_PER_SAMPLE


@dataclass
class WindowReservation(PcmAppendReservation):
    owner: Qwen3OmniDuplexPcmBuffer
    operation_id: str
    payload: dict[str, object]
    raw: bytes
    _active: bool = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return len(self.raw)

    def commit(self) -> None:
        if self._active:
            self._active = False
            self.owner.reservations.remove(self)

    def rollback(self) -> None:
        if self._active:
            self.owner.buffer[:0] = self.raw
            self.commit()


@dataclass
class Qwen3OmniDuplexPcmBuffer(PcmAppendBuffer):
    """Hold incoming PCM and release it only in exact 7680-sample windows."""

    buffer: bytearray = field(default_factory=bytearray)
    reservations: list[WindowReservation] = field(default_factory=list)

    @property
    def pending_byte_count(self) -> int:
        return len(self.buffer)

    def clear(self) -> None:
        for reservation in self.reservations:
            reservation._active = False
        self.reservations.clear()
        self.buffer.clear()

    def retain_unconfirmed_pcm_for_barge_in(self) -> bool:
        # Reservations are in wire order. Restore them before cancelling their
        # tasks, whose independent rollbacks would otherwise prepend in task order.
        if self.reservations:
            self.buffer[:0] = b"".join(reservation.raw for reservation in self.reservations)
            for reservation in self.reservations:
                reservation._active = False
            self.reservations.clear()
        return True

    def clear_force_listen(self) -> None:
        return None

    def has_pending(self) -> bool:
        return bool(self.buffer)

    def has_reserved(self) -> bool:
        return bool(self.reservations)

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> PcmAppendReservation | None:
        del chunk_period_ms
        if payload.get("format") != "pcm_f32le" or payload.get("sample_rate_hz") != 16000:
            raise ValueError("Qwen3-Omni-Duplex requires normalized 16 kHz pcm_f32le")
        if payload.get("video_frames"):
            raise ValueError("Qwen3-Omni-Duplex Stage 0 does not accept video frames")
        raw = base64.b64decode(payload.get("audio", ""), validate=True)
        if len(raw) % _BYTES_PER_SAMPLE:
            raise ValueError("Invalid float32 PCM length")
        self.buffer.extend(raw)
        if not allow_emit or len(self.buffer) < WINDOW_BYTES:
            return None
        window = bytes(self.buffer[:WINDOW_BYTES])
        del self.buffer[:WINDOW_BYTES]
        reservation = WindowReservation(
            self,
            operation_id,
            {
                "audio": base64.b64encode(window).decode(),
                "format": "pcm_f32le",
                "sample_rate_hz": 16000,
            },
            window,
        )
        self.reservations.append(reservation)
        return reservation

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        del operation_id, chunk_period_ms
        if self.buffer:
            raise ValueError(
                f"Qwen3-Omni-Duplex commit leaves {len(self.buffer)} bytes, not a whole {WINDOW_BYTES}-byte window"
            )
        return None

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        del chunk_period_ms
        if self.buffer:
            raise ValueError("Qwen3-Omni-Duplex cannot flush a partial audio window")
        return None
