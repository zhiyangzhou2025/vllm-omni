# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.audio_input import SophonAudioInput
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import TurnAction, TurnCheck

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _frames(count, amplitude):
    return np.full(count * 320, amplitude, dtype=np.float32)


@pytest.mark.parametrize("chunk", [320, 773, 24000])
def test_input_keeps_frame_aligned_preroll_and_distinct_snapshots(chunk):
    audio = SophonAudioInput()
    pcm = np.concatenate((_frames(40, 0.004), _frames(15, 0.08), _frames(12, 0)))
    original = pcm.copy()
    events = [event for start in range(0, pcm.size, chunk) for event in audio.feed(pcm[start : start + chunk])]
    started, spec, check = events
    assert started.action == TurnAction.SPEECH_STARTED and started.end_sample == 43 * 320
    assert spec.action == TurnAction.START_SPECULATION and spec.end_sample == 58 * 320
    assert isinstance(check.action, TurnCheck) and check.end_sample == 65 * 320
    release = audio.complete(check.action, 0.8)
    assert release.action == TurnAction.RELEASE_MODEL and release.end_sample == 67 * 320
    pcm.fill(-1)
    for event in (spec, check, release):
        np.testing.assert_array_equal(event.audio, original[13 * 320 : event.end_sample])
    assert not np.shares_memory(spec.audio, check.audio)
    assert not np.shares_memory(check.audio, release.audio)


def test_input_resume_invalidates_old_check_and_keeps_the_same_utterance():
    audio = SophonAudioInput()
    prefix = np.concatenate((_frames(15, 0.1), _frames(10, 0)))
    _, early, pending = list(audio.feed(prefix))
    resumed = np.concatenate((_frames(3, 0.2), _frames(10, 0)))
    cancelled, later = list(audio.feed(resumed))
    assert cancelled.action == TurnAction.CANCEL_SPECULATION
    assert later.action == TurnAction.START_SPECULATION
    np.testing.assert_array_equal(later.audio, np.concatenate((prefix, resumed[: 6 * 320])))
    np.testing.assert_array_equal(early.audio, prefix[: 18 * 320])
    assert audio.complete(pending.action, 1.0) is None
    [check] = list(audio.feed(_frames(1, 0)))
    assert isinstance(check.action, TurnCheck) and check.action.generation != pending.action.generation
    assert audio.complete(check.action, 0.7).action == TurnAction.RELEASE_MODEL


def test_input_ignores_short_noise_and_fallback_keeps_the_current_audio():
    audio = SophonAudioInput()
    events = list(audio.feed(np.concatenate((_frames(4, 0.09), _frames(31, 0)))))
    assert [event.action for event in events] == [TurnAction.SPEECH_STARTED, TurnAction.DISCARD_SHORT]
    assert events[-1].audio is None
    pcm = np.concatenate((_frames(6, 0.14), _frames(100, 0)))
    started, check, released = list(audio.feed(pcm))
    assert started.action == TurnAction.SPEECH_STARTED
    assert isinstance(check.action, TurnCheck)
    assert released.action == TurnAction.RELEASE_FALLBACK
    np.testing.assert_array_equal(released.audio, pcm)
    assert audio.complete(check.action, 1.0) is None


def test_merge_caps_previous_audio_at_onset_and_keeps_input_clock():
    audio = SophonAudioInput()
    previous = np.repeat(np.linspace(0, 1, 6001, dtype=np.float32), 320)
    onset = _frames(3, 0.1)
    [started] = list(audio.feed(onset))
    assert started.action == TurnAction.SPEECH_STARTED
    audio.merge_at_onset(previous)
    assert not list(audio.feed(_frames(9, 0)))
    spec, check = list(audio.feed(_frames(1, 0)))
    assert spec.action == TurnAction.START_SPECULATION and isinstance(check.action, TurnCheck)
    assert spec.end_sample == 13 * 320
    np.testing.assert_array_equal(spec.audio, np.concatenate((previous[4 * 320 :], onset, _frames(10, 0))))


def test_input_clear_drops_partial_frame_and_preserves_clock():
    audio = SophonAudioInput()
    partial = np.full(100, 0.2, dtype=np.float32)
    assert list(audio.feed(partial)) == []
    audio.clear()
    [started] = list(audio.feed(_frames(3, 0.1)))
    assert started.action == TurnAction.SPEECH_STARTED
    assert started.end_sample == 100 + 3 * 320


@pytest.mark.parametrize("pcm", [np.ones((2, 3)), np.ones(320), np.full(320, np.nan, dtype=np.float32)])
def test_input_rejects_pcm_outside_the_decoded_contract(pcm):
    audio = SophonAudioInput()
    with pytest.raises(ValueError, match="mono float32 PCM"):
        list(audio.feed(pcm))
    [started] = list(audio.feed(_frames(3, 0.1)))
    assert started.end_sample == 3 * 320
