# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""会话内按回复和 epoch 跟踪新音频的传输写出。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from vllm_omni.engine.duplex.commands import AudioWritten
from vllm_omni.engine.duplex.events import AudioDelta, ReceiptedAudioDelta

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession


@dataclass(slots=True)
class _ResponseWrites:
    response_id: str
    epoch: int
    on_written: Callable[[AudioWritten], None]
    emitted: int = 0
    written: int = 0
    sealed: bool = False


class AudioWriteReceipts:
    def __init__(self, session: DuplexEngineSession) -> None:
        self._session = session
        self._response: _ResponseWrites | None = None

    @property
    def bound(self) -> bool:
        return self._response is not None

    def bind(self, response_id: str, on_written: Callable[[AudioWritten], None]) -> None:
        """绑定唯一回复 ID；新绑定自动使旧回执失效。"""
        self._response = _ResponseWrites(response_id, self._session.epoch, on_written)

    def seal(self, response_id: str) -> None:
        """停止标记新块；最后一次写出可能晚于合成结束，不能阻塞无回执的消费者。"""
        response = self._target(response_id, self._session.epoch)
        if response is not None:
            response.sealed = True
            if response.written == response.emitted:
                self.retire(response_id)

    def retire(self, response_id: str) -> None:
        if self._response is not None and self._response.response_id == response_id:
            self._response = None

    def _target(self, response_id: str | None, epoch: int) -> _ResponseWrites | None:
        response = self._response
        if response is not None and (response.response_id, response.epoch) == (response_id, epoch):
            if epoch == self._session.epoch:
                return response
        return None

    def tag(self, event: AudioDelta) -> AudioDelta:
        """仅标记绑定回复实际投影后的 24 kHz 单声道 PCM16。"""
        epoch = self._session.epoch if event.epoch is None else event.epoch
        response = self._target(event.response_id, epoch)
        if response is None or response.sealed or isinstance(event, ReceiptedAudioDelta):
            return event
        if event.format != "pcm16" or event.sample_rate_hz != 24000:
            return event
        pcm = event.audio
        if not pcm or len(pcm) % 2:
            return event
        response.emitted += 1
        return ReceiptedAudioDelta(
            **{field.name: getattr(event, field.name) for field in fields(AudioDelta)},
            write_sequence=response.emitted,
            write_samples=len(pcm) // 2,
        )

    def receive(self, receipt: AudioWritten) -> None:
        response = self._target(receipt.response_id, receipt.epoch)
        if response is None or not response.written < receipt.sequence <= response.emitted:
            return
        if receipt.samples <= 0 or not math.isfinite(receipt.sent_at):
            return
        # 单写者按发送顺序入队；未发送、失效或仅记日志的块可留下空号。
        response.written = receipt.sequence
        if response.sealed and response.written == response.emitted:
            self.retire(receipt.response_id)
        response.on_written(receipt)
