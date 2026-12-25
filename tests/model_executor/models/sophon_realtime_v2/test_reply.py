# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio

import numpy as np
import pytest
import pytest_asyncio

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.audio_input import SophonAudioInput
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.reply import ReplyOutput, SophonReplies
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.stage0 import SpeakerClause
from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.turn_driver import SophonTurnDriver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _pcm(voiced, silent=0):
    return np.repeat(np.array([0.05] * voiced + [0.0] * silent, dtype=np.float32), 320)


class _Output(ReplyOutput):
    sent_seconds = 0.0
    remaining_seconds = 0.0

    def __init__(self, events):
        self.events = events
        self.events.append("open")
        self.draining = asyncio.Event()
        self.drained = asyncio.Event()
        self.segment_draining = asyncio.Event()
        self.segment_drained = asyncio.Event()

    async def flush_segment(self):
        self.events.append("segment_final")
        self.segment_draining.set()
        await self.segment_drained.wait()
        self.events.append("segment_drained")

    async def append(self, text):
        self.events.append(text)

    async def finish(self):
        self.events.append("final")
        self.draining.set()
        await self.drained.wait()
        self.events.append("done")

    def abort(self, *, failed):
        self.events.append("failed" if failed else "cancelled")


class _Session:
    def __init__(self, *, audio_input=None):
        self.events = []
        self.opened = asyncio.Event()
        self.thoughts = asyncio.Queue()
        self.clauses = asyncio.Queue()
        self.checks = asyncio.Queue()
        self.instructions = "instructions"
        self.language = "en"
        self.replies = SophonReplies(
            self,
            identity="identity",
            instructions=lambda: self.instructions,
            language=lambda: self.language,
            timeout_s=5,
            open_output=self.open_output,
            on_failure=lambda: self.events.append("error"),
        )
        self.driver = SophonTurnDriver(
            self,
            language="zh",
            last_said=self.replies.last_said,
            on_action=self.replies.on_action,
            check_timeout_s=1,
            audio_input=audio_input,
        )

    def open_output(self):
        self.output = _Output(self.events)
        self.opened.set()
        return self.output

    async def classify(self, question, audio, *, timeout_s):
        future = asyncio.get_running_loop().create_future()
        self.checks.put_nowait(future)
        return await future

    async def think(self, user, history, *, identity, on_thought, timeout_s):
        future = asyncio.get_running_loop().create_future()
        self.thoughts.put_nowait((user, history, identity, on_thought, future))
        await future

    async def speak_clause(self, user, history, **kwargs):
        future = asyncio.get_running_loop().create_future()
        self.clauses.put_nowait((user, history, kwargs, future))
        return await future

    async def release(self):
        check = await asyncio.wait_for(self.checks.get(), 1)
        check.set_result((0.9, 0.0))
        await self.driver._task


@pytest_asyncio.fixture
async def session():
    session = _Session()
    try:
        yield session
    finally:
        await session.driver.clear()
        await session.replies.close()


async def test_speculation_waits_for_release_and_reuses_audio_until_output_drains(session):
    s = session
    s.driver.feed(_pcm(15, 3))
    user, history, identity, update, thinker = await asyncio.wait_for(s.thoughts.get(), 1)
    first, _, args, clause = await asyncio.wait_for(s.clauses.get(), 1)
    assert first is user and not history and identity == "identity"
    assert args["instructions"] == "instructions" and args["spoken"] == ""
    np.testing.assert_array_equal(user.audio, _pcm(15, 3))
    args["on_text"]("draft")
    update("early", False)
    clause.set_result(SpeakerClause("Hello!", False))
    await asyncio.sleep(0)
    assert not s.events and s.clauses.empty() and not s.replies.last_said()
    s.instructions = "updated instructions"
    update("latest", True)
    s.driver.feed(_pcm(0, 7))
    await s.release()
    second, _, args, clause = await asyncio.wait_for(s.clauses.get(), 1)
    assert second is user and args["spoken"] == "Hello!"
    assert args["instructions"] == "instructions"
    assert args["thought"] == "latest" and args["thought_finished"]
    assert s.events == ["open", "Hello!"]
    task = s.replies._current.task
    clause.set_result(SpeakerClause(" Goodbye.", True))
    await asyncio.wait_for(s.output.draining.wait(), 1)
    assert not s.replies.last_said() and not task.done()
    s.output.drained.set()
    await asyncio.wait_for(task, 1)
    assert thinker.cancelled()
    assert s.events == ["open", "Hello!", " Goodbye.", "final", "done"]
    assert s.replies.last_said() == "Hello! Goodbye."
    s.driver.feed(_pcm(15, 3))
    _, history, args, _ = await asyncio.wait_for(s.clauses.get(), 1)
    assert len(history) == 1 and history[0].user is user and history[0].assistant == s.replies.last_said()
    assert args["instructions"] == "updated instructions"


async def test_resumed_speech_retracts_draft_and_late_callbacks_cannot_touch_replacement(session):
    s = session
    s.driver.feed(_pcm(15, 3))
    *_, old_update, old_thinker = await asyncio.wait_for(s.thoughts.get(), 1)
    _, _, old_args, old_clause = await asyncio.wait_for(s.clauses.get(), 1)
    old_clause.set_result(SpeakerClause("Withdrawn!", True))
    await asyncio.sleep(0)
    s.driver.feed(_pcm(4, 10))
    user, history, _, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    np.testing.assert_array_equal(user.audio, np.concatenate((_pcm(15, 3), _pcm(4, 3))))
    assert old_thinker.cancelled() and not history and not s.events
    _, _, _, clause = await asyncio.wait_for(s.clauses.get(), 1)
    update("fresh", False)
    old_update("stale", True)
    old_args["on_text"]("late")
    await s.release()
    clause.set_result(SpeakerClause("New!", False))
    _, _, args, _ = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["thought"] == "fresh" and not args["thought_finished"]
    assert s.events == ["open", "New!"]


async def test_fallback_without_speculation_uses_release_audio_and_close_joins_tasks(session):
    s = session
    pcm = _pcm(6, 100)
    s.driver.feed(pcm)
    *_, thinker = await asyncio.wait_for(s.thoughts.get(), 1)
    user, _, _, clause = await asyncio.wait_for(s.clauses.get(), 1)
    np.testing.assert_array_equal(user.audio, pcm)
    check = await asyncio.wait_for(s.checks.get(), 1)
    await s.driver.clear()
    await s.replies.close()
    assert check.cancelled() and thinker.cancelled() and clause.cancelled()
    assert not s.replies._tasks and not s.events


async def test_speculative_failure_is_private_and_release_starts_new_reply(session):
    s = session
    s.driver.feed(_pcm(15, 3))
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    task = s.replies._current.task
    clause.set_exception(RuntimeError("private"))
    await asyncio.wait_for(task, 1)
    assert not s.events
    s.driver.feed(_pcm(0, 7))
    await s.release()
    user, _, _, clause = await asyncio.wait_for(s.clauses.get(), 1)
    np.testing.assert_array_equal(user.audio, _pcm(15, 10))
    task = s.replies._current.task
    clause.set_exception(RuntimeError("released"))
    await asyncio.wait_for(task, 1)
    assert s.events == ["error"] and not s.replies.last_said()


@pytest.mark.parametrize("sent, merge", [(7.999, True), (8.0, False)])
async def test_barge_in_during_drain_uses_delivered_duration_and_full_release_audio(session, sent, merge):
    s = session
    initial = _pcm(15, 10)
    s.driver.feed(initial)
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    await s.release()
    old = s.replies._current.task
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    update("complete", True)
    clause.set_result(SpeakerClause("Previous.", True))
    await asyncio.wait_for(s.opened.wait(), 1)
    await asyncio.wait_for(s.output.draining.wait(), 1)
    s.output.sent_seconds = sent
    new = _pcm(15, 3)
    s.driver.feed(new)
    assert s.events == ["open", "Previous.", "final", "cancelled"]
    user, history, _, _ = await asyncio.wait_for(s.clauses.get(), 1)
    await asyncio.gather(old, return_exceptions=True)
    assert old.cancelled()
    np.testing.assert_array_equal(user.audio, np.concatenate((initial, new)) if merge else new)
    assert [turn.assistant for turn in history] == ([] if merge else ["Previous."])
    assert s.replies.last_said() == ("" if merge else "Previous.")


async def test_barge_in_before_first_output_reuses_speech_count_and_preroll(session):
    s = session
    initial = _pcm(15, 10)
    s.driver.feed(initial)
    *_, old_clause = await asyncio.wait_for(s.clauses.get(), 1)
    await s.release()
    new = np.concatenate((_pcm(0, 4), _pcm(3, 3)))
    s.driver.feed(new)
    user, history, _, _ = await asyncio.wait_for(s.clauses.get(), 1)
    assert old_clause.cancelled() and not history and not s.events
    np.testing.assert_array_equal(user.audio, np.concatenate((initial, new)))


@pytest.mark.parametrize(
    "draft", ["答案是这个。", "有两个。", "Yes, definitely.", "It is logically invalid.", "It costs 42."]
)
async def test_guard_discards_premature_conclusion_and_rewrites_from_published_prefix(session, draft):
    s = session
    s.driver.feed(_pcm(15, 3))
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    clause.set_result(SpeakerClause(draft, True))
    _, _, args, filler = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["filler"] and args["spoken"] == " Let me"
    filler.set_result(SpeakerClause(" check!", True))
    update("verified", True)
    assert not s.events
    s.driver.feed(_pcm(0, 7))
    await s.release()
    _, _, args, _ = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["spoken"] == " Let me check!" and args["thought"] == "verified"
    assert not args["filler"] and s.events == ["open", " Let me check!"]


async def test_guard_rejects_unsafe_fillers_and_waits_for_complete_thought(session):
    s = session
    s.driver.feed(_pcm(15, 10))
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    await s.release()
    for expected in ("", " Let me", "", " Hold on, let me", ""):
        _, _, args, clause = await asyncio.wait_for(s.clauses.get(), 1)
        assert args["spoken"] == expected
        clause.set_result(SpeakerClause(" 42.", True))
    await asyncio.sleep(0)
    update("partial", False)
    await asyncio.sleep(0)
    assert not s.events and s.clauses.empty()
    update("done", True)
    _, _, args, clause = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["thought_finished"] and args["spoken"] == ""
    clause.set_result(SpeakerClause(" 43.", True))
    await asyncio.wait_for(s.opened.wait(), 1)
    assert s.events == ["open", " 43.", "final"]


async def test_eos_during_playback_rechecks_with_finished_thought_and_no_filler(session):
    s = session
    s.driver.feed(_pcm(15, 10))
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    await s.release()
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    clause.set_result(SpeakerClause("This is still being played.", True))
    await asyncio.wait_for(s.opened.wait(), 1)
    await asyncio.wait_for(s.output.segment_draining.wait(), 1)
    assert s.clauses.empty() and not s.output.draining.is_set()
    update("final answer", True)
    await asyncio.sleep(0)
    assert s.clauses.empty()
    s.output.segment_drained.set()
    _, _, args, last = await asyncio.wait_for(s.clauses.get(), 1)
    assert not args["filler"] and args["thought"] == "final answer"
    last.set_result(SpeakerClause(" Conclusion.", True))
    await asyncio.wait_for(s.output.draining.wait(), 1)
    assert s.events == [
        "open",
        "This is still being played.",
        "segment_final",
        "segment_drained",
        " Conclusion.",
        "final",
    ]


async def test_short_eos_fills_once_then_empty_clause_waits_for_last_sentence(session):
    s = session
    s.driver.feed(_pcm(15, 10))
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    await s.release()
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    s.language = "zh"
    clause.set_result(SpeakerClause("Hi.", True))
    _, _, args, filler = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["filler"] and args["spoken"] == "Hi. Let me"
    filler.set_result(SpeakerClause(" see.", True))
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    clause.set_result(SpeakerClause("", True))
    await asyncio.wait_for(s.output.segment_draining.wait(), 1)
    assert not s.output.draining.is_set()
    assert s.events == ["open", "Hi.", " Let me see.", "segment_final"]
    s.output.segment_drained.set()
    update("verified", True)
    _, _, args, clause = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["thought_finished"] and args["spoken"] == "Hi. Let me see."
    clause.set_result(SpeakerClause(" The answer is 42.", True))
    await asyncio.wait_for(s.output.draining.wait(), 1)
    assert s.events[-2:] == [" The answer is 42.", "final"]


async def test_first_empty_clause_waits_for_release_and_thought_progress(session):
    s = session
    s.driver.feed(_pcm(15, 3))
    *_, update, _ = await asyncio.wait_for(s.thoughts.get(), 1)
    *_, clause = await asyncio.wait_for(s.clauses.get(), 1)
    clause.set_result(SpeakerClause("", True))
    update("more", False)
    await asyncio.sleep(0)
    assert s.clauses.empty() and not s.events
    s.driver.feed(_pcm(0, 7))
    await s.release()
    _, _, args, _ = await asyncio.wait_for(s.clauses.get(), 1)
    assert args["thought"] == "more" and not s.events


async def test_input_limit_withdraws_private_speculation_without_opening_response():
    session = _Session(audio_input=SophonAudioInput(max_turn_frames=60))
    try:
        session.driver.feed(_pcm(15, 10))
        _, _, _, _, thought = await asyncio.wait_for(session.thoughts.get(), 1)
        _, _, _, clause = await asyncio.wait_for(session.clauses.get(), 1)
        check = await asyncio.wait_for(session.checks.get(), 1)
        session.driver.feed(_pcm(100, 0))
        check.set_result((1.0, 0.0))
        async with asyncio.timeout(1):
            while not thought.cancelled() or not clause.cancelled():
                await asyncio.sleep(0)
        assert session.driver._task is None
        assert not session.events and not session.replies.last_said()
    finally:
        await session.driver.clear()
        await session.replies.close()
