# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-owned PCM and turn control for Sophon Realtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal

import numpy as np

from vllm_omni.engine.duplex.config import DuplexTurnState
from vllm_omni.engine.duplex.plugin import DuplexPcmController
from vllm_omni.engine.duplex.realtime_events import (
    clear_input_buffer,
    emit_input_speech_started,
    emit_input_speech_stopped,
)
from vllm_omni.engine.duplex.session import helpers
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload

from .audio_input import SOPHON_INPUT_RATE, SophonAudioInput, TurnInputEvent
from .realtime_reply import SophonRealtimeReply
from .reply import SophonReplies
from .turn import TurnAction
from .turn_driver import SophonTurnDriver

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.plugin import EncodeAudio
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

    from .stage0 import SophonStage0
    from .talker_input import SophonTalkerInput


class VisionSlot:
    """Newest-picture TTL slot (the official gateway's ``se.frame`` / VIS_TTL)."""

    def __init__(self, ttl_s: float = 10.0, clock: Callable[[], float] | None = None) -> None:
        import time as _time

        self._ttl = ttl_s
        self._clock = clock or _time.monotonic
        self._frame: tuple[float, str] | None = None

    def note(self, url: str | None) -> None:
        self._frame = (self._clock(), url) if url else None

    def current(self) -> str | None:
        frame = self._frame
        if frame is None:
            return None
        arrived, url = frame
        if url is None or self._clock() - arrived > self._ttl:
            return None
        return url


class SophonPcmController(DuplexPcmController):
    def __init__(
        self,
        runner: DuplexSessionRunner,
        stage: SophonStage0,
        make_talker_input: Callable[[], SophonTalkerInput],
        *,
        encode_audio: EncodeAudio,
        identity: str,
        language: Literal["en", "zh"] | Callable[[], Literal["en", "zh"]],
        timeout_s: float,
        check_timeout_s: float,
        question_language: Literal["en", "zh"] | None = None,
        default_instructions: str = "",
        audio_input: SophonAudioInput | None = None,
    ) -> None:
        self._runner = runner
        self._closed = False

        def clear_tool_result() -> None:
            current = runner.session.runtime_config
            if "sophon_tool_result" in current:
                updated = dict(current)
                updated.pop("sophon_tool_result", None)
                runner.session.replace_runtime_config(updated)

        def pending_tool_result() -> dict[str, object] | None:
            return runner.session.runtime_config.get("sophon_tool_result") or None  # type: ignore[return-value]

        async def wait_for_tool_result(call_id: str, timeout: float = 30.0) -> str:
            """Return the result text once it matches call_id.

            Wakes on every runtime-config generation bump (a function_call_output
            install bumps it), so a matching result is picked up immediately.
            """
            import asyncio as _asyncio
            loop = _asyncio.get_running_loop()
            deadline = loop.time() + timeout
            last_generation = runner.session.config_generation
            while loop.time() < deadline:
                result = pending_tool_result()
                if isinstance(result, dict) and str(result.get("call_id", "")) == call_id:
                    clear_tool_result()
                    return str(result.get("output", ""))
                generation = runner.session.config_generation
                # An unrelated config bump still warrants an immediate recheck;
                # otherwise idle-poll slowly.
                interval = 0.02 if generation != last_generation else 0.25
                last_generation = generation
                await _asyncio.sleep(interval)
            return "error: the tool did not answer in time"

        async def publish_function_call(call: dict[str, str], filler_response_id: str | None = None) -> None:
            await runner.model.expose_function_call(call, response_id=filler_response_id)

        def emit_thought_event(kind: str, delta: str) -> None:
            # Mirrors the official gateway's opt-in thought events: emitted only
            # when the client set extra_body.thought_events on the session.
            if runner.session.runtime_config.get("sophon_thought_events"):
                runner.out.emit({
                    "type": kind,
                    "session_id": runner.session.session_id,
                    **({"delta": delta} if kind == "thought.delta" else {}),
                })

        # ---- vision: newest-picture TTL slot (official gateway VIS_TTL) ---- #
        vision = VisionSlot()
        self._vision = vision

        self._replies = SophonReplies(
            stage,
            identity=identity,
            instructions=lambda: runner.session.config.instructions or default_instructions,
            timeout_s=timeout_s,
            open_output=lambda: SophonRealtimeReply(
                runner, make_talker_input, encode_audio=encode_audio, timeout_s=timeout_s
            ),
            on_failure=lambda: runner.out.emit_error("sophon_reply_failed", "Sophon could not produce a reply"),
            language=language,
            tools=lambda: runner.session.runtime_config.get("sophon_tools") or None,
            pending_tool_result=pending_tool_result,
            clear_tool_result=clear_tool_result,
            on_function_call=publish_function_call,
            wait_for_tool_result=wait_for_tool_result,
            on_thought_event=emit_thought_event,
            current_image=vision.current,
        )
        self._turn = SophonTurnDriver(
            stage,
            language=question_language or (language() if callable(language) else language),
            last_said=self._replies.last_said,
            on_action=self._on_action,
            check_timeout_s=check_timeout_s,
            audio_input=audio_input,
        )

    def _on_action(self, event: TurnInputEvent) -> np.ndarray | None:
        runner = self._runner
        if self._closed or runner.closing:
            return None
        projector = runner.out.projector
        assert projector is not None
        end_ms = event.end_sample * 1000 // SOPHON_INPUT_RATE
        if event.action is TurnAction.SPEECH_STARTED:
            previous = self._replies.on_action(event)
            runner.session.mark_user_input_activity()
            assert event.onset_sample is not None
            start_ms = event.onset_sample * 1000 // SOPHON_INPUT_RATE
            runner.out.emit_events(emit_input_speech_started(projector, audio_start_ms=start_ms))
            return previous
        released = event.action in (TurnAction.RELEASE_MODEL, TurnAction.RELEASE_FALLBACK)
        if released or event.action in (TurnAction.DISCARD_SHORT, TurnAction.INPUT_LIMIT):
            item_id = projector.active_input_item_id
            assert item_id is not None
            runner.out.emit_events(emit_input_speech_stopped(projector, item_id=item_id, audio_end_ms=end_ms))
            clear_input_buffer(projector)
            if released:
                committed = helpers.commit_audio_input(runner.session, realtime_item_id=item_id)
                runner.out.emit(
                    helpers.audio_committed_payload(runner.session, committed=committed, realtime_item_id=item_id)
                )
            else:
                runner.session.transition_turn(DuplexTurnState.IDLE)
                if event.action is TurnAction.INPUT_LIMIT:
                    runner.out.emit_error(
                        "input_backpressure", "Sophon discarded an audio turn that exceeded its limit"
                    )
        return self._replies.on_action(event)

    def append_audio(self, payload: Mapping[str, object]) -> None:
        if self._closed or self._runner.closing:
            return
        raw = decode_pcm_f32le_payload(
            payload, sample_rate_hz=SOPHON_INPUT_RATE, model="Sophon", check_finite=False, allow_raw_bytes=True
        )
        self._turn.feed(np.frombuffer(raw, dtype="<f4"))

    def append_image(self, payload: Mapping[str, object]) -> None:
        """Store the latest picture in the TTL slot (official gateway VIS_TTL = 10 s).

        Accepts the same formats as the official gateway (gateway.py:700-702):
          - ``{"image": "<base64>"}`` — raw base64 JPEG/PNG
          - ``{"image": "data:image/...;base64,..."}`` — data URL
          - ``{"image_url": "data:image/...;base64,..."}`` — data URL under image_url
        Video frames carried alongside audio (``video_frames`` list) are handled
        in ``append_audio``; this method is for the dedicated
        ``input_image_buffer.append`` / ``input_image.append`` events.
        """
        if self._closed or self._runner.closing:
            return
        raw = payload.get("image") or payload.get("image_url") or payload.get("frame") or ""
        if not isinstance(raw, str) or not raw:
            return
        url = raw if raw.startswith("data:image/") else ("data:image/jpeg;base64," + raw)
        self._vision.note(url)

    def clear_image(self) -> None:
        """Drop the stored picture immediately (input_image_buffer.clear)."""
        if self._closed:
            return
        self._vision.note(None)

    async def clear_input(self, *, cancel_unpublished: bool = False) -> None:
        self._replies.cancel_pending(cancel_unpublished=cancel_unpublished)
        await self._turn.clear()

    def cancel_response(self) -> None:
        self._replies.cancel()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._replies.cancel()
        await self._turn.clear()
        await self._replies.close()
