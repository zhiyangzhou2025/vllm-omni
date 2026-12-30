# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Sophon v2's four-choice turn question and private reply-release policy."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal

# The checkpoint gateway's seed-0 letter order, indexed by semantic choice.
_QUESTION = {
    "zh": (
        "助手刚才说的是：“{}”",
        "用户说：",
        "问题：用户现在处于什么话轮状态？\n\n选项：\n"
        "A. 句子没说完，还在继续\nB. 还在组织语言，或要求先等一下\n"
        "C. 简短附和，不是要接话\nD. 话说完了，可以接话\n\n请只回答正确选项的字母。",
        "D",
        "C",
    ),
    "en": (
        'The assistant had just said: "{}"',
        "The user said: ",
        "Question: Has the user finished speaking?\n\nOptions:\n"
        "A. just a backchannel, not taking the turn\nB. not finished, still talking\n"
        "C. finished, the assistant can reply\nD. hesitating or asking to wait\n\n"
        "Answer with only the letter of the correct option.",
        "C",
        "A",
    ),
}
TURN_TOP_LOGPROBS = 20


@dataclass(frozen=True, slots=True)
class TurnQuestion:
    prompt: str
    finished_letter: str
    backchannel_letter: str

    def probabilities(self, tokens: Iterable[tuple[str, float]]) -> tuple[float, float]:
        """Return P(finished) and P(backchannel), normalized over A–D only."""
        scores: dict[str, float] = {}
        for token, score in tokens:
            letter = token.strip()
            if letter in ("A", "B", "C", "D"):
                scores[letter] = max(scores.get(letter, -math.inf), score)
        logits = [scores.get(letter, -1e9) for letter in "ABCD"]
        peak = max(logits)
        weights = dict(zip("ABCD", (math.exp(logit - peak) for logit in logits)))
        total = sum(weights.values())
        return weights[self.finished_letter] / total, weights[self.backchannel_letter] / total


def turn_question(language: Literal["zh", "en"] = "zh", last_said: str = "") -> TurnQuestion:
    previous, before, after, finished, backchannel = _QUESTION[language]
    said = " ".join(last_said.split())[-300:]
    prefix = previous.format(said) + "\n\n" if said else ""
    return TurnQuestion(f"{prefix}{before}<|audio|>\n\n{after}", finished, backchannel)


# Frame counts for the package gateway's default 20 ms cadence. The nominal
# 50 ms spec and 350 ms check land on the 60 ms and 360 ms frame boundaries.
# Thresholds and fallback aligned with the official gateway TurnConfig defaults
# (core/turn.py:58-60): checks [0.2,0.35,0.5,0.8,1.3,2.0]s,
# thrs [0.8,0.7,0.55,0.4,0.3,0.2], fallback 1.4s.
_CHECKS = ((10, 0.8), (18, 0.7), (25, 0.55), (40, 0.4), (65, 0.3), (70, 0.2))
_FALLBACK_FRAMES = 70   # 1.4s — matches official gateway default fallback
SOPHON_ONSET_FRAMES = 3  # keep original 3-frame onset (60ms); official 5-frame is 100ms


class TurnAction(Enum):
    SPEECH_STARTED = auto()
    DISCARD_SHORT = auto()
    INPUT_LIMIT = auto()
    START_SPECULATION = auto()
    CANCEL_SPECULATION = auto()
    RELEASE_MODEL = auto()
    RELEASE_FALLBACK = auto()


@dataclass(frozen=True, slots=True)
class TurnCheck:
    generation: int
    threshold: float


class SophonTurnPolicy:
    """One session's pause policy, fed ordered 20 ms voiced/unvoiced frames.

    The caller owns PCM, snapshots, tasks and response delivery. It applies
    actions in order before feeding another frame, and completes each check
    exactly once (with ``None`` on request failure). A release promotes the
    current speculative reply, or starts a reply if none was prepared. This
    policy never publishes audio or creates a public response.
    """

    def __init__(self) -> None:
        self._generation = 0
        self._check: TurnCheck | None = None
        self._clear_turn()

    def _clear_turn(self) -> None:
        self._active = False
        self._onset = 0
        self._speech = 0
        self._silence = 0
        self._next_check = 0
        self._speculating = False

    def reset(self) -> None:
        """Forget pending work when the caller clears or closes input."""
        self._check = None
        self.discard_turn()

    def discard_turn(self) -> None:
        """Discard this turn without freeing a classifier request still running."""
        self._generation += 1
        self._clear_turn()

    def merge_at_onset(self, frames: int) -> None:
        """The gateway counts the entire prior turn, including pauses, as speech."""
        assert self._active and self._speech == SOPHON_ONSET_FRAMES
        self._speech += frames

    def advance(self, voiced: bool) -> list[TurnAction | TurnCheck]:
        if not self._active:
            self._onset = self._onset + 1 if voiced else 0
            if self._onset < SOPHON_ONSET_FRAMES:
                return []
            self._generation += 1
            self._active = True
            self._speech = self._onset
            return [TurnAction.SPEECH_STARTED]

        if voiced:
            resumed = self._silence != 0
            self._speech += 1
            self._silence = self._next_check = 0
            if resumed:
                self._generation += 1
                if self._speculating:
                    self._speculating = False
                    return [TurnAction.CANCEL_SPECULATION]
            return []

        self._silence += 1
        if self._speech < 6:
            if self._silence > 30:
                self._clear_turn()
                return [TurnAction.DISCARD_SHORT]
            return []

        actions: list[TurnAction | TurnCheck] = []
        spec_pause = 10 if self._speech >= 300 else 3
        if not self._speculating and self._speech >= 15 and self._silence >= spec_pause:
            self._speculating = True
            actions.append(TurnAction.START_SPECULATION)
        if self._check is None and self._next_check < len(_CHECKS):
            frames, threshold = _CHECKS[self._next_check]
            if self._silence >= frames:
                self._next_check += 1
                self._check = TurnCheck(self._generation, threshold)
                actions.append(self._check)
        if self._silence >= _FALLBACK_FRAMES:
            self._clear_turn()
            actions.append(TurnAction.RELEASE_FALLBACK)
        return actions

    def complete(self, check: TurnCheck, finished: float | None) -> TurnAction | None:
        if check is not self._check:
            return None
        self._check = None
        if not self._active or check.generation != self._generation:
            return None
        if finished is not None and finished >= check.threshold:
            self._clear_turn()
            return TurnAction.RELEASE_MODEL
        return None
