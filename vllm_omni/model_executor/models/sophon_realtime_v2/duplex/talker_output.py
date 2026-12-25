# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""把放行后的分句交给 Talker，单独记录传输端确认的播放时长。"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from .reply import ReplyOutput
from .talker_input import SophonTalkerInput, TalkerTextAppend

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.session.text_stream import SessionTextStreams, TextStream


class SophonTalkerOutput(ReplyOutput):
    def __init__(
        self,
        streams: SessionTextStreams,
        encoder: SophonTalkerInput,
        *,
        timeout_s: float,
        on_text: Callable[[str], None],
        on_audio: Callable[[RequestOutput], None],
        on_abort: Callable[[bool], None],
    ) -> None:
        self._streams = streams
        self._timeout_s = timeout_s
        self._on_audio = on_audio
        self._stream: TextStream | None = None
        self._encoder = encoder
        self._on_text = on_text
        self._on_abort = on_abort
        self._started = self._closed = self._aborted = False
        self._samples = 0
        self._playback_end = 0.0

    def note_sent(self, samples: int, *, sent_at: float) -> None:
        """只在该回复的新 24 kHz 单声道音频写出成功后计时，不计排队或重放。"""
        if not self._aborted and samples > 0:
            self._samples += samples
            self._playback_end = max(self._playback_end, sent_at) + samples / 24000

    @property
    def sent_seconds(self) -> float:
        return self._samples / 24000

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self._playback_end - time.monotonic())

    async def _push(self, stream: TextStream, text: str, *, final: bool) -> None:
        update = self._encoder.push(text, final=final)
        if isinstance(update, TalkerTextAppend):
            await stream.append(update.token_ids, final=update.final)
        elif update is not None:
            await stream.start(update, final=final)
            self._started = True

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Sophon Talker output already closed")

    async def append(self, text: str) -> None:
        self._check_open()
        if self._stream is None:
            self._stream = self._streams.open(stage_id=1, timeout_s=self._timeout_s, on_output=self._on_audio)
        await self._push(self._stream, text, final=False)
        if text:
            self._on_text(text)

    async def flush_segment(self) -> None:
        self._check_open()
        stream = self._stream
        if stream is None:
            return
        await self._push(stream, "", final=True)
        if self._started:
            await stream.drain()
        self._stream = None
        self._started = False
        self._encoder = self._encoder.new_segment()

    async def finish(self) -> None:
        await self.flush_segment()
        self._closed = True

    def abort(self, *, failed: bool) -> None:
        if not self._closed:
            self._closed = self._aborted = True
            if self._stream is not None:
                self._stream.abort()
            self._on_abort(failed)
