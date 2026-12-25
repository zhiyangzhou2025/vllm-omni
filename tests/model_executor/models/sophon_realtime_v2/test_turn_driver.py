# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn import TurnAction, turn_question
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn_driver import SophonTurnDriver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _pcm(voiced, silent=0):
    return np.repeat(np.array([0.05] * voiced + [0.0] * silent, dtype=np.float32), 320)


class _Classifier:
    def __init__(self):
        self.calls = asyncio.Queue()

    async def classify(self, question, pcm, *, timeout_s):
        result = asyncio.get_running_loop().create_future()
        self.calls.put_nowait((question, pcm, timeout_s, result))
        return await result


def _driver():
    classifier = _Classifier()
    actions = []
    driver = SophonTurnDriver(
        classifier, language="en", last_said=lambda: "Earlier reply.", on_action=actions.append, check_timeout_s=0.9
    )
    return driver, classifier.calls, actions


async def test_resume_preserves_in_flight_check_but_drops_its_result():
    driver, calls, actions = _driver()
    try:
        first = _pcm(15, 10)
        driver.feed(first)
        prompt, snapshot, timeout, old = await asyncio.wait_for(calls.get(), timeout=1)
        assert prompt == turn_question("en", "Earlier reply.")
        assert timeout == 0.9
        np.testing.assert_array_equal(snapshot, first)
        first_task = driver._task
        second = _pcm(4, 10)
        driver.feed(second)
        assert not old.done()
        assert calls.empty()
        old.set_result((1.0, 0.0))
        await first_task
        assert [event.action for event in actions] == [
            TurnAction.SPEECH_STARTED,
            TurnAction.START_SPECULATION,
            TurnAction.CANCEL_SPECULATION,
            TurnAction.START_SPECULATION,
        ]
        extra = _pcm(0, 1)
        driver.feed(extra)
        _, snapshot, _, current = await asyncio.wait_for(calls.get(), timeout=1)
        np.testing.assert_array_equal(snapshot, np.concatenate((first, second, extra)))
        current_task = driver._task
        driver.feed(extra)
        current.set_result((0.71, 0.0))
        await current_task
        assert actions[-1].action == TurnAction.RELEASE_MODEL
        np.testing.assert_array_equal(actions[-1].audio, np.concatenate((first, second, extra, extra)))
    finally:
        await driver.clear()


async def test_clear_cancels_check_and_next_turn_can_check():
    driver, calls, actions = _driver()
    try:
        driver.feed(_pcm(15, 10))
        *_, old = await asyncio.wait_for(calls.get(), timeout=1)
        await driver.clear()
        assert old.cancelled()
        assert driver._task is None
        driver.feed(_pcm(15, 10))
        *_, current = await asyncio.wait_for(calls.get(), timeout=1)
        task = driver._task
        current.set_result((0.95, 0.0))
        await task
        assert [event.action for event in actions].count(TurnAction.RELEASE_MODEL) == 1
    finally:
        await driver.clear()


async def test_failed_check_frees_slot_and_backchannel_does_not_release():
    driver, calls, actions = _driver()
    try:
        driver.feed(_pcm(15, 10))
        *_, failed = await asyncio.wait_for(calls.get(), timeout=1)
        task = driver._task
        failed.set_exception(RuntimeError("no logprobs"))
        await task
        driver.feed(_pcm(0, 8))
        *_, current = await asyncio.wait_for(calls.get(), timeout=1)
        task = driver._task
        current.set_result((0.0, 1.0))
        await task
        assert [event.action for event in actions] == [TurnAction.SPEECH_STARTED, TurnAction.START_SPECULATION]
    finally:
        await driver.clear()
