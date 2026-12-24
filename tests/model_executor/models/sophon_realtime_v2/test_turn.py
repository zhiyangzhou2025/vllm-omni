# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import (
    SophonTurnPolicy,
    TurnAction,
    TurnCheck,
    turn_question,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _frames(policy, voiced, count):
    return [action for _ in range(count) for action in policy.advance(voiced)]


def _first_check(policy):
    assert _frames(policy, True, 15) == [TurnAction.SPEECH_STARTED]
    assert _frames(policy, False, 9) == [TurnAction.START_SPECULATION]
    (check,) = policy.advance(False)
    assert isinstance(check, TurnCheck)
    return check


def test_question_preserves_audio_boundary_and_context_tail():
    question = turn_question("en", "start " + "x" * 295 + "\n  tail ")
    assert question.prompt == (
        f'The assistant had just said: "{"x" * 295} tail"\n\n'
        "The user said: <|audio|>\n\nQuestion: Has the user finished speaking?\n\nOptions:\n"
        "A. just a backchannel, not taking the turn\nB. not finished, still talking\n"
        "C. finished, the assistant can reply\nD. hesitating or asking to wait\n\n"
        "Answer with only the letter of the correct option."
    )
    assert turn_question().prompt.startswith("用户说：<|audio|>\n\n问题：")


@pytest.mark.parametrize(("language", "expected"), [("en", (0.5, 0.25)), ("zh", (0.25, 0.5))])
def test_probabilities_use_best_variant_and_only_the_four_choices(language, expected):
    tokens = [("not an option", 0), ("C", -9), ("  C\n", -1), (" A", -1.69314718056), ("D", -1.69314718056)]
    assert turn_question(language).probabilities(tokens) == pytest.approx(expected)


def test_no_option_tokens_matches_reference_uniform_distribution():
    assert turn_question().probabilities([("other", 0)]) == (0.25, 0.25)


@pytest.mark.parametrize(("speech", "pause"), [(15, 3), (299, 3), (300, 10)])
def test_speculation_starts_on_the_first_due_frame(speech, pause):
    policy = SophonTurnPolicy()
    assert _frames(policy, True, speech) == [TurnAction.SPEECH_STARTED]
    assert _frames(policy, False, pause - 1) == []
    actions = policy.advance(False)
    assert actions[0] is TurnAction.START_SPECULATION
    if pause == 10:
        assert isinstance(actions[1], TurnCheck)
    else:
        assert actions == [TurnAction.START_SPECULATION]


def test_all_check_thresholds_and_fallback_at_frame_100():
    policy = SophonTurnPolicy()
    assert _frames(policy, True, 6) == [TurnAction.SPEECH_STARTED]
    checked = []
    released = []
    for number in range(1, 101):
        for action in policy.advance(False):
            if isinstance(action, TurnCheck):
                checked.append((number, action.threshold))
                # A 2 s check is queued before fallback but runs after the frame returns.
                if number != 100:
                    assert policy.complete(action, None if number == 10 else 0.0) is None
                else:
                    last = action
            else:
                released.append((number, action))
    assert checked == [(10, 0.7), (18, 0.6), (25, 0.5), (40, 0.35), (65, 0.25), (100, 0.15)]
    assert released == [(100, TurnAction.RELEASE_FALLBACK)]
    assert policy.complete(last, 1.0) is None


def test_model_releases_once_at_inclusive_threshold():
    policy = SophonTurnPolicy()
    check = _first_check(policy)
    assert policy.complete(check, check.threshold) is TurnAction.RELEASE_MODEL
    assert policy.complete(check, 1.0) is None
    assert _frames(policy, False, 100) == []


def test_resumed_speech_invalidates_late_result_without_opening_second_check():
    policy = SophonTurnPolicy()
    stale = _first_check(policy)
    assert policy.advance(True) == [TurnAction.CANCEL_SPECULATION]
    assert _frames(policy, False, 10) == [TurnAction.START_SPECULATION]
    assert policy.complete(stale, 1.0) is None
    (current,) = policy.advance(False)
    assert current.generation > stale.generation
    assert policy.complete(current, 1.0) is TurnAction.RELEASE_MODEL


def test_short_noise_discards_only_after_600_ms_of_silence():
    policy = SophonTurnPolicy()
    assert _frames(policy, True, 3) == [TurnAction.SPEECH_STARTED]
    assert _frames(policy, False, 30) == []
    assert policy.advance(False) == [TurnAction.DISCARD_SHORT]
    assert _frames(policy, False, 100) == []


def test_old_or_other_session_result_does_not_consume_current_slot():
    policy, other = SophonTurnPolicy(), SophonTurnPolicy()
    old = _first_check(policy)
    other_check = _first_check(other)
    assert other_check == old  # Same generation and threshold, different ownership.
    assert policy.complete(other_check, 1.0) is None
    policy.reset()
    new = _first_check(policy)
    assert policy.complete(old, 1.0) is None
    assert policy.complete(new, 1.0) is TurnAction.RELEASE_MODEL
    assert other.complete(other_check, 1.0) is TurnAction.RELEASE_MODEL
