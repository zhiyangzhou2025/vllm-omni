# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project a released Sophon reply through the session's Realtime output path."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm_omni.model_executor.common.duplex.data_plane import join_audio_chunks
from vllm_omni.model_executor.common.request_outputs import (
    audio_sample_count,
    audio_value,
    multimodal_output,
    sample_rate_hz,
    unwrap_request_output,
)
from vllm_omni.protocol.duplex.action_records import STATUS_TRUNCATED_INTERRUPTION

from .reply import ReplyOutput
from .talker_output import SophonTalkerOutput

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.commands import AudioWritten
    from vllm_omni.engine.duplex.plugin import EncodeAudio
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

    from .talker_input import SophonTalkerInput

_OUTPUT_RATE = 24000


class SophonRealtimeReply(ReplyOutput):
    def __init__(
        self,
        runner: DuplexSessionRunner,
        make_input: Callable[[], SophonTalkerInput],
        *,
        encode_audio: EncodeAudio,
        timeout_s: float,
    ) -> None:
        session = runner.session
        if runner.closing or session.active_response_id is not None:
            raise asyncio.CancelledError
        self._runner = runner
        self._epoch = session.epoch
        self._encode = encode_audio
        self._generated_samples = 0
        self._closed = False
        self._talker = None
        if "audio" in session.config.resolved_modalities:
            self._talker = SophonTalkerOutput(
                runner.text_streams,
                make_input(),
                timeout_s=timeout_s,
                on_text=self._emit_text,
                on_audio=self._emit_audio,
                on_abort=self._end_aborted,
            )
        if session.last_response_id is not None:
            runner.out.write_receipts.retire(session.last_response_id)
        self.response_id = session.begin_response()
        if self._talker is not None:
            runner.out.write_receipts.bind(self.response_id, self._note_written)
        runner.out.emit(runner.model.response_created_payload(self.response_id, epoch=self._epoch))

    def _is_current(self) -> bool:
        session = self._runner.session
        return not self._runner.closing and (session.epoch, session.active_response_id) == (
            self._epoch,
            self.response_id,
        )

    def _emit(self, kind: str, **fields: object) -> None:
        self._runner.out.emit(
            {
                "type": kind,
                "session_id": self._runner.session.session_id,
                "response_id": self.response_id,
                "epoch": self._epoch,
                **fields,
            }
        )

    def _emit_text(self, text: str) -> None:
        if self._closed or not self._is_current() or not text:
            return
        self._runner.session.append_assistant_text(text)
        if self._talker is None:
            self._emit("response.text.delta", delta=text)
        else:
            self._emit("response.output_audio.delta", text=text, model_speak=True)

    def _emit_audio(self, output: RequestOutput) -> None:
        if self._closed or not self._is_current():
            return
        request, completion = unwrap_request_output(output)
        multimodal = multimodal_output(request, completion)
        audio = join_audio_chunks(audio_value(multimodal))
        samples = audio_sample_count(audio)
        if not samples:
            return
        rate = sample_rate_hz(multimodal, default=_OUTPUT_RATE)
        if rate != _OUTPUT_RATE:
            raise ValueError("Sophon Code2Wav must produce 24 kHz audio")
        encoded = self._encode(audio, rate, "pcm", None)
        if not encoded:
            raise RuntimeError("Could not encode Sophon Code2Wav output")
        self._generated_samples += samples
        session = self._runner.session
        # Shared ACK bounds use emitted audio. Sophon's turn policy uses only write receipts.
        elapsed_ms = round(self._generated_samples * 1000 / rate)
        session.mark_audio_sent(elapsed_ms, text_requires_complete_audio=True)
        self._emit(
            "response.output_audio.delta",
            audio=encoded,
            format="pcm",
            sample_rate_hz=rate,
            audio_duration_ms=elapsed_ms,
            model_speak=True,
            playback=session.playback.as_dict(),
        )

    def _note_written(self, receipt: AudioWritten) -> None:
        if self._talker is not None:
            self._talker.note_sent(receipt.samples, sent_at=receipt.sent_at)

    @property
    def sent_seconds(self) -> float:
        return self._talker.sent_seconds if self._talker is not None else 0.0

    @property
    def remaining_seconds(self) -> float:
        return self._talker.remaining_seconds if self._talker is not None else 0.0

    async def append(self, text: str) -> None:
        if self._closed or not self._is_current():
            raise asyncio.CancelledError
        if self._talker is None:
            self._emit_text(text)
        else:
            await self._talker.append(text)

    async def flush_segment(self) -> None:
        if self._closed or not self._is_current():
            raise asyncio.CancelledError
        if self._talker is not None:
            await self._talker.flush_segment()

    async def emit_function_call(self, function_call: dict[str, str]) -> None:
        """Publish a tool call inside this response, before finish().

        Mirrors the official gateway's on_call: the call events land inside the
        filler response rather than in a separate response created by expose_function_call.
        """
        if self._closed or not self._is_current():
            raise asyncio.CancelledError
        await self._runner.model.expose_function_call(function_call, response_id=self.response_id)

    async def finish(self) -> None:
        if self._closed or not self._is_current():
            raise asyncio.CancelledError
        if self._talker is not None:
            await self._talker.finish()
        if not self._is_current():
            raise asyncio.CancelledError
        self._closed = True
        self._runner.out.write_receipts.seal(self.response_id)
        if self._talker is not None:
            self._runner.session.mark_audio_sent(audio_complete=True)
        self._runner.model.finish_response(self.response_id)

    def abort(self, *, failed: bool) -> None:
        if self._closed:
            return
        self._closed = True
        if self._talker is None:
            self._end_aborted(failed)
        else:
            self._talker.abort(failed=failed)

    def _end_aborted(self, failed: bool) -> None:
        runner = self._runner
        runner.out.write_receipts.retire(self.response_id)
        runner.ctx.manager.invalidate_output(runner.session.session_id, self.response_id, through_epoch=self._epoch)
        if not self._is_current():
            return
        session = runner.session
        session.end_response(commit_text=False, seal_status=STATUS_TRUNCATED_INTERRUPTION)
        session.release_response_history_snapshot(self.response_id)
        session.release_response_playback(self.response_id)
        playback = session.playback.as_dict()
        session.clear_playback_cursor()
        if not failed:
            self._emit("audio.cancelled", reason="interrupted", playback=playback, committed=False)
            return
        self._emit(
            "response.done",
            status="failed",
            status_details={"type": "failed", "reason": "sophon_synthesis_failed"},
            playback=playback,
            committed=False,
        )
