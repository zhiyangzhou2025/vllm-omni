# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon framing and per-action audio snapshots for the turn controller."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .turn import SophonTurnPolicy, TurnAction, TurnCheck

SOPHON_INPUT_RATE = 16_000
_FRAME_SAMPLES = 320
_PREROLL_FRAMES = 30
_MAX_MERGED_FRAMES = 6000
_INITIAL_NOISE = 0.003


@dataclass(frozen=True, slots=True, eq=False)
class TurnInputEvent:
    action: TurnAction | TurnCheck
    end_sample: int
    audio: np.ndarray | None = None


class SophonAudioInput:
    """Consume ordered mono float32 PCM; callers must exhaust each feed before the next.

    Snapshots are separate from the mutable input and include the frame that
    triggered the action. On a later model release the current snapshot can
    be longer than the one given to the speculative reply or to the check.
    """

    def __init__(self) -> None:
        self._policy = SophonTurnPolicy()
        self._preroll: deque[np.ndarray] = deque(maxlen=_PREROLL_FRAMES)
        self._frames: list[np.ndarray] = []
        self._tail = np.empty(0, dtype=np.float32)
        self._noise = _INITIAL_NOISE
        self._end_sample = 0

    def feed(self, pcm: np.ndarray) -> Iterator[TurnInputEvent]:
        if pcm.ndim != 1 or pcm.dtype != np.float32 or not np.isfinite(pcm).all():
            raise ValueError("Sophon expects finite mono float32 PCM at 16000 Hz")
        samples = np.concatenate((self._tail, pcm)) if self._tail.size else pcm
        end = samples.size // _FRAME_SAMPLES * _FRAME_SAMPLES
        self._tail = samples[end:].copy()
        for start in range(0, end, _FRAME_SAMPLES):
            frame = samples[start : start + _FRAME_SAMPLES].copy()
            self._end_sample += _FRAME_SAMPLES
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            voiced = rms > max(0.01, 4.0 * self._noise)
            if self._frames:
                self._frames.append(frame)
            else:
                self._preroll.append(frame)
                if not voiced:
                    self._noise = 0.98 * self._noise + 0.02 * min(rms, 0.05)
            for action in self._policy.advance(voiced):
                if action == TurnAction.SPEECH_STARTED:
                    self._frames = list(self._preroll)
                    self._preroll.clear()
                yield self._event(action)

    def merge_at_onset(self, previous: np.ndarray) -> None:
        """Prepend a released snapshot before consuming the next incoming frame."""
        frames = previous.reshape(-1, _FRAME_SAMPLES)
        self._policy.merge_at_onset(len(frames))
        keep = _MAX_MERGED_FRAMES - len(self._frames)
        self._frames[:0] = list(frames[-keep:].copy())

    def complete(self, check: TurnCheck, finished: float | None) -> TurnInputEvent | None:
        action = self._policy.complete(check, finished)
        return None if action is None else self._event(action)

    def clear(self) -> None:
        """Drop partial audio and invalidate outstanding checks without rewinding the input clock."""
        self._policy.reset()
        self._frames.clear()
        self._preroll.clear()
        self._end_sample += self._tail.size
        self._tail = np.empty(0, dtype=np.float32)

    def _event(self, action: TurnAction | TurnCheck) -> TurnInputEvent:
        audio = None
        if isinstance(action, TurnCheck) or action in (
            TurnAction.START_SPECULATION,
            TurnAction.RELEASE_MODEL,
            TurnAction.RELEASE_FALLBACK,
        ):
            audio = np.concatenate(self._frames)
        if action in (TurnAction.DISCARD_SHORT, TurnAction.RELEASE_MODEL, TurnAction.RELEASE_FALLBACK):
            self._frames.clear()
        return TurnInputEvent(action, self._end_sample, audio)
