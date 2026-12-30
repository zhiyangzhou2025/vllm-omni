# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Connect ordered PCM and live private turn checks to the Sophon controller."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from vllm.logger import init_logger

from .audio_input import SophonAudioInput, TurnInputEvent
from .turn import TurnAction, TurnCheck, turn_question

if TYPE_CHECKING:
    import numpy as np

    from .stage0 import SophonStage0

logger = init_logger(__name__)


class SophonTurnDriver:
    """Single-loop audio/check owner. The sink receives only actions, not model output.

    Feed, clear, and the action sink are serialized by the controller. Resumed
    speech invalidates an in-flight check but does not cancel it: it retains
    the classifier slot until completion, matching the reference gateway.
    """

    def __init__(
        self,
        stage: SophonStage0,
        *,
        language: Literal["zh", "en"],
        last_said: Callable[[], str],
        on_action: Callable[[TurnInputEvent], np.ndarray | None],
        check_timeout_s: float,
        audio_input: SophonAudioInput | None = None,
    ) -> None:
        self._stage = stage
        self._input = SophonAudioInput() if audio_input is None else audio_input
        self._language = language
        self._last_said = last_said
        self._on_action = on_action
        self._check_timeout_s = check_timeout_s
        self._task: asyncio.Task[None] | None = None

    def feed(self, pcm: np.ndarray) -> None:
        for event in self._input.feed(pcm):
            if not isinstance(event.action, TurnCheck):
                previous = self._on_action(event)
                if previous is not None:
                    assert event.action == TurnAction.SPEECH_STARTED
                    self._input.merge_at_onset(previous)
                continue
            assert event.audio is not None
            assert self._task is None
            self._task = asyncio.create_task(self._run_check(event.action, event.audio), name="sophon-turn-check")

    async def clear(self) -> None:
        """Invalidate pending checks and join private cleanup before resetting input."""
        self._input.clear()
        if self._task is not None:
            task, self._task = self._task, None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run_check(self, check: TurnCheck, pcm: np.ndarray) -> None:
        finished = None
        t_check = time.monotonic()
        try:
            question = turn_question(self._language, self._last_said())
            finished, _ = await self._stage.classify(question, pcm, timeout_s=self._check_timeout_s)
            logger.info("Sophon turn check ok: dt=%.3fs p=%s", time.monotonic() - t_check, finished)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Sophon turn check failed after %.3fs: %s", time.monotonic() - t_check, type(exc).__name__)
        finally:
            if self._task is asyncio.current_task():
                self._task = None
                event = self._input.complete(check, finished)
                if event is not None:
                    self._on_action(event)
