# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-local speculative replies. Only released clauses reach the output port."""

from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from vllm.logger import init_logger

from .tool_calls import TOOL_FILLER, TOOL_ROUNDS, TOOL_WAIT, call_xml, tool_result_note

from .audio_input import SOPHON_INPUT_RATE, TurnInputEvent
from .clause_policy import END_SECONDS, FILLERS, HOLD_SECONDS, QUIET_SECONDS, estimated_seconds, guarded
from .prompts import HISTORY_TURNS, SpokenTurn, ToolMessage, UserTurn
from .stage0 import SophonStage0, SpeakerClause
from .turn import TurnAction

if TYPE_CHECKING:
    import numpy as np


logger = init_logger(__name__)


class ReplyOutput(ABC):
    """One released response. Never shared between successive replies."""

    @property
    @abstractmethod
    def sent_seconds(self) -> float:
        """Duration delivered to the client, not generated or queued audio."""

    @property
    @abstractmethod
    def remaining_seconds(self) -> float:
        """Estimated remaining playback from delivered audio."""

    @abstractmethod
    async def append(self, text: str) -> None:
        """Accept one new clause, applying backpressure if needed."""

    @abstractmethod
    async def flush_segment(self) -> None:
        """Finalize and drain any current synthesis without ending the reply."""

    @abstractmethod
    async def finish(self) -> None:
        """Finalize text once and drain all trailing output."""

    @abstractmethod
    def abort(self, *, failed: bool) -> None:
        """Invalidate delivery synchronously; the session owns downstream cleanup."""

    async def emit_function_call(self, function_call: dict[str, str]) -> None:
        """Optional: publish a tool call inside this response before finish()."""


@dataclass(eq=False)
class _Reply:
    user: UserTurn
    history: tuple[SpokenTurn, ...]
    instructions: str
    fillers: tuple[str, ...]
    task: asyncio.Task[None] = field(init=False)
    released: asyncio.Event = field(default_factory=asyncio.Event)
    release_audio: np.ndarray | None = None
    output: ReplyOutput | None = None
    thought: str = ""
    thought_done: bool = False
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    spoken: str = ""
    first_clause_at: float = 0.0
    # Completed tool call/result pairs in this turn, for history rendering.
    tool_messages: tuple[ToolMessage, ...] = ()
    # Thought-event state: last snapshot pushed as delta, done flag sent.
    # Only populated when on_thought_event is wired in; harmless otherwise.
    _thought_emitted: str = ""
    _thought_event_done: bool = False

    async def wait_for_thought(self, seconds: float) -> None:
        try:
            async with asyncio.timeout(seconds):
                while not self.thought_done:
                    self.updated.clear()
                    await self.updated.wait()
        except TimeoutError:
            pass

    async def flush_segment(self) -> None:
        if self.output is not None:
            await self.output.flush_segment()

    async def wait_while_playing(self) -> None:
        if self.output is None or self.thought_done:
            return
        estimated_end = self.first_clause_at + estimated_seconds(self.spoken)
        flushed = False
        while not self.thought_done:
            remaining = max(self.output.remaining_seconds, estimated_end - asyncio.get_running_loop().time())
            if remaining <= QUIET_SECONDS:
                break
            if not flushed:
                await self.flush_segment()
                flushed = True
                continue  # Recheck the playback horizon after the segment drains.
            await self.wait_for_thought(min(0.03, remaining - QUIET_SECONDS))

    def update(self, thought: str, done: bool) -> None:
        self.thought = thought
        self.thought_done = done
        self.updated.set()


class SophonReplies:
    """Consume ordered TurnDriver actions without ever blocking PCM ingress."""

    def __init__(
        self,
        stage: SophonStage0,
        *,
        identity: str,
        instructions: str | Callable[[], str],
        timeout_s: float,
        open_output: Callable[[], ReplyOutput],
        on_failure: Callable[[], None],
        language: Literal["en", "zh"] | Callable[[], Literal["en", "zh"]] = "en",
        tools: Callable[[], list[object] | None] | None = None,
        pending_tool_result: Callable[[], dict[str, object] | None] | None = None,
        clear_tool_result: Callable[[], None] | None = None,
        on_function_call: Callable[[dict[str, str], str | None], object] | None = None,
        wait_for_tool_result: Callable[[str, float], object] | None = None,
        on_thought_event: Callable[[str, str], None] | None = None,
        current_image: Callable[[], str | None] | None = None,
    ) -> None:
        self._language = language
        self._stage = stage
        self._identity = identity
        self._instructions = instructions
        self._timeout_s = timeout_s
        self._open_output = open_output
        self._on_failure = on_failure
        self._tools = tools or (lambda: None)
        self._pending_tool_result = pending_tool_result or (lambda: None)
        self._clear_tool_result = clear_tool_result or (lambda: None)
        self._on_function_call = on_function_call
        self._wait_for_tool_result_fn = wait_for_tool_result
        self._on_thought_event = on_thought_event
        self._current_image = current_image or (lambda: None)
        self._history: deque[SpokenTurn] = deque(maxlen=HISTORY_TURNS)
        self._current: _Reply | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    def last_said(self) -> str:
        return self._history[-1].assistant if self._history else ""

    def _make_thought_emitter(self, reply: _Reply) -> Callable[[str, bool], None]:
        """Wrap reply.update to also emit thought.delta / thought.done events."""
        on_event = self._on_thought_event

        def emit(thought: str, done: bool) -> None:
            reply.update(thought, done)
            if on_event is None:
                return
            # Emit incremental delta since last emitted snapshot.
            already = reply._thought_emitted
            if thought != already:
                delta = thought[len(already):]
                if delta:
                    on_event("thought.delta", delta)
                reply._thought_emitted = thought
            # Emit thought.done exactly once per reply.
            if done and not reply._thought_event_done:
                reply._thought_event_done = True
                on_event("thought.done", "")

        return emit

    def on_action(self, event: TurnInputEvent) -> np.ndarray | None:
        """Only a new onset may return PCM to prepend to the current input."""
        if event.action == TurnAction.SPEECH_STARTED:
            reply = self._current
            if reply is not None:
                sent = reply.output.sent_seconds if reply.output is not None else 0.0
                if sent < 8.0 and reply.release_audio is not None:
                    self.cancel(merged=True)
                    return reply.release_audio
                self.cancel()
        elif event.action in (TurnAction.CANCEL_SPECULATION, TurnAction.INPUT_LIMIT):
            self.cancel_pending()
        elif event.action == TurnAction.START_SPECULATION:
            assert event.audio is not None
            self._start(event.audio)
        elif event.action in (TurnAction.RELEASE_MODEL, TurnAction.RELEASE_FALLBACK):
            assert event.audio is not None
            reply = self._current or self._start(event.audio)
            reply.release_audio = event.audio
            reply.released.set()
        return None

    def _start(self, audio: np.ndarray) -> _Reply:
        assert self._current is None
        language = self._language() if callable(self._language) else self._language
        instructions = self._instructions() if callable(self._instructions) else self._instructions
        # The newest picture within its TTL rides with the next user turn,
        # exactly like the official gateway's start_reply/release path.
        user = UserTurn(audio, image=self._current_image())
        reply = _Reply(user, tuple(self._history), instructions, FILLERS[language])
        self._current = reply
        reply.task = asyncio.create_task(self._run(reply), name="sophon-reply")
        self._tasks.add(reply.task)
        reply.task.add_done_callback(self._tasks.discard)
        return reply

    def cancel_pending(self, *, cancel_unpublished: bool = False) -> None:
        reply = self._current
        if reply is not None and (not reply.released.is_set() or (cancel_unpublished and reply.output is None)):
            self.cancel()

    def cancel(self, *, merged: bool = False) -> None:
        reply = self._current
        if reply is None:
            return
        self._retire(reply, merged=merged)
        reply.task.cancel()
        if reply.output is not None:
            reply.output.abort(failed=False)

    def _retire(self, reply: _Reply, *, merged: bool = False) -> None:
        self._current = None
        if not merged and reply.released.is_set() and reply.spoken.strip():
            self._history.append(SpokenTurn(reply.user, reply.spoken.strip(), reply.tool_messages))

    async def close(self) -> None:
        self.cancel()
        # Withdrawn replies may still be retiring private stage requests.
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._history.clear()

    async def _think(self, reply: _Reply) -> None:
        try:
            await self._stage.think(
                reply.user, reply.history, identity=self._identity,
                on_thought=self._make_thought_emitter(reply), timeout_s=self._timeout_s
            )
        except Exception as exc:
            # Like the gateway, let the Speaker use the last available thought.
            logger.warning("Sophon Thinker failed: %s", type(exc).__name__)
        finally:
            reply.update(reply.thought, True)

    async def _run(self, reply: _Reply) -> None:
        if self._tools():
            await self._run_tool_mode(reply)
            return
        thinker = asyncio.create_task(self._think(reply), name="sophon-thinker")
        try:
            await self._speak(reply)
            if self._current is reply and reply.output is not None:
                await reply.output.finish()
        except asyncio.CancelledError:
            if self._current is reply and reply.output is not None:
                reply.output.abort(failed=False)
            raise
        except Exception as exc:
            logger.warning("Sophon reply failed: %s", type(exc).__name__)
            if self._current is reply and reply.released.is_set():
                if reply.output is None:
                    self._on_failure()
                else:
                    reply.output.abort(failed=True)
        finally:
            if self._current is reply:
                self._retire(reply)
            if not thinker.done():
                thinker.cancel()
                await asyncio.gather(thinker, return_exceptions=True)

    async def _run_tool_mode(self, reply: _Reply) -> None:
        """Tool mode: Thinker and Speaker filler run concurrently after </think> closes.

        As soon as the Thinker stream closes its ``</think>`` block, a concurrent
        Speaker filler is started (matching gateway.py:773-791 — the TWAIT path).
        The filler plays while the Thinker finishes generating the ``<tool_call>``
        block.  Both requests land on stage-0 together so vLLM batches them.

        If the Thinker decides there is no tool call (direct answer), the already-
        started filler is cancelled and _speak() runs normally.  If a tool call is
        found the filler response is drained and finished before the call is
        published, preserving the non-resumable-session constraint.
        """
        try:
            carry: list[dict[str, object]] = []
            base_thought = ""
            for round_index in range(TOOL_ROUNDS):
                tools = self._tools()
                if not tools:
                    break

                reply.thought = base_thought
                reply.thought_done = False

                language = self._language() if callable(self._language) else self._language
                filler_text = TOOL_FILLER.get(language, TOOL_FILLER["en"])

                # Filler task holder: set inside on_thought_closed, which fires
                # on the event-loop thread the moment </think> closes — before
                # the thinker task itself finishes.  Using create_task there
                # ensures the filler request hits stage-0 while the Thinker
                # is still generating the <tool_call> block, so vLLM batches
                # both requests together.
                filler_task: list[asyncio.Task[str | None]] = []

                def _start_filler_now() -> None:
                    if not filler_task:  # fire exactly once
                        filler_task.append(asyncio.create_task(
                            self._speak_filler_and_finish(reply, filler_text),
                            name="sophon-speaker-filler",
                        ))

                # Thinker task: runs think_with_tools, fires _start_filler_now early.
                call_result: list[dict[str, object] | None] = [None]
                thinker_done = asyncio.Event()

                async def thinker_round() -> None:
                    try:
                        call_result[0] = await self._stage.think_with_tools(
                            reply.user,
                            reply.history,
                            identity=self._identity,
                            tools=tools,
                            on_thought=self._make_thought_emitter(reply),
                            timeout_s=self._timeout_s,
                            carry=carry,
                            base_thought=base_thought,
                            on_thought_closed=_start_filler_now,
                        )
                        reply.update(reply.thought, True)
                    except Exception as exc:
                        logger.warning("Sophon Thinker (tool round) failed: %s", type(exc).__name__)
                        reply.update(reply.thought, True)
                    finally:
                        # Ensure filler is always started (budget-exhausted path
                        # may never fire </think>).
                        _start_filler_now()
                        thinker_done.set()

                thinker = asyncio.create_task(thinker_round(), name="sophon-thinker-tool")
                await reply.released.wait()

                # Wait for the Thinker to finish and get the tool call result.
                try:
                    await asyncio.wait_for(asyncio.shield(thinker_done.wait()), timeout=self._timeout_s)
                except TimeoutError:
                    thinker.cancel()
                    await asyncio.gather(thinker, return_exceptions=True)

                call = call_result[0]

                if call is None:
                    # No tool call: Thinker answered directly.  If the filler
                    # task already emitted audio (the common case when </think>
                    # and output.finished land in the same tick), finish it
                    # cleanly so the client's filler response closes properly,
                    # then let _speak write the real answer into a new response.
                    if filler_task:
                        t = filler_task[0]
                        if not t.done():
                            # Still generating — cancel before any audio escapes.
                            t.cancel()
                            await asyncio.gather(t, return_exceptions=True)
                            if reply.output is not None:
                                reply.output.abort(failed=False)
                        elif reply.output is not None:
                            # Already finished its audio; close the response.
                            await reply.output.finish()
                        reply.output = None
                    await self._speak(reply)
                    if self._current is reply and reply.output is not None:
                        await reply.output.finish()
                    return

                # Tool call found: drain and finish the filler response.
                if not filler_task:
                    # _start_filler_now never fired (budget-exhausted path with
                    # no </think>): start filler now synchronously.
                    filler_response_id = await self._speak_filler_and_finish(reply, filler_text)
                else:
                    filler_response_id = await filler_task[0]
                reply.output = None

                if self._on_function_call is not None:
                    published = self._on_function_call(call, filler_response_id)
                    if inspect.isawaitable(published):
                        await published

                output_text = await self._wait_for_tool_result(str(call.get("call_id", "")))
                record_xml = call_xml(str(call.get("name", "")), str(call.get("arguments", "{}")))
                carry.append({"role": "assistant", "content": record_xml})
                carry.append({"role": "tool", "content": output_text})
                reply.tool_messages = (*reply.tool_messages, ToolMessage(record_xml, output_text))
                reply._thought_event_done = False
                note = tool_result_note(str(call.get("name", "")), str(call.get("arguments", "{}")), output_text)
                base_thought = (base_thought + "\n" + note).strip()

            # Rounds exhausted or tools withdrawn: answer with current thought.
            await self._speak(reply)
            if self._current is reply and reply.output is not None:
                await reply.output.finish()
        except asyncio.CancelledError:
            if self._current is reply and reply.output is not None:
                reply.output.abort(failed=False)
            raise
        except Exception as exc:
            logger.warning("Sophon reply failed: %s", type(exc).__name__)
            if self._current is reply and reply.released.is_set():
                if reply.output is None:
                    self._on_failure()
                else:
                    reply.output.abort(failed=True)
        finally:
            if self._current is reply:
                self._retire(reply)

    async def _wait_for_tool_result(self, call_id: str) -> str:
        if self._wait_for_tool_result_fn is not None:
            coro = self._wait_for_tool_result_fn(call_id, TOOL_WAIT)
            if inspect.isawaitable(coro):
                return str(await coro)
        # Fallback: simple poll.
        deadline = asyncio.get_running_loop().time() + TOOL_WAIT
        while asyncio.get_running_loop().time() < deadline:
            result = self._pending_tool_result()
            if isinstance(result, dict) and str(result.get("call_id", "")) == call_id:
                self._clear_tool_result()
                return str(result.get("output", ""))
            await asyncio.sleep(0.05)
        return "error: the tool did not answer in time"

    async def _speak_filler_and_finish(self, reply: _Reply, filler: str) -> str | None:
        """Speak a short filler line, drain output, and return the closed response_id."""
        await reply.released.wait()
        if reply.output is None:
            reply.output = self._open_output()
            reply.first_clause_at = asyncio.get_running_loop().time()
        response_id: str | None = getattr(reply.output, "response_id", None)
        if filler:
            await reply.output.append(filler)
            reply.spoken += filler
        await reply.output.finish()
        return response_id

    async def _write(self, reply: _Reply, prefix: str = "") -> SpeakerClause:
        reply.updated.clear()
        clause = await self._stage.speak_clause(
            reply.user,
            reply.history,
            instructions=reply.instructions,
            thought=reply.thought,
            thought_finished=reply.thought_done,
            spoken=reply.spoken + prefix,
            on_text=lambda draft: None,
            timeout_s=self._timeout_s,
            filler=bool(prefix),
        )
        if self._current is not reply:
            raise asyncio.CancelledError
        return SpeakerClause(prefix + clause.text, False) if prefix else clause

    async def _publish(self, reply: _Reply, text: str) -> None:
        await reply.released.wait()
        if reply.output is None:
            # Long questions get a further chance to resume without a public response.
            if reply.user.audio is not None and reply.user.audio.size >= 6 * SOPHON_INPUT_RATE:
                await asyncio.sleep(0.5)
            reply.output = self._open_output()
            reply.first_clause_at = asyncio.get_running_loop().time()
        await reply.output.append(text)
        if self._current is not reply:
            raise asyncio.CancelledError
        reply.spoken += text

    async def _speak(self, reply: _Reply) -> None:
        empty = fills = endings = 0
        held = False
        prefix = ""
        for _ in range(80):
            clause = await self._write(reply, prefix)
            prefix = ""
            if not clause.text.strip():
                if reply.output is None:
                    await reply.released.wait()
                    if empty >= 3:
                        raise RuntimeError("Sophon Speaker produced no reply")
                    empty += 1
                    if not reply.thought_done:
                        try:
                            async with asyncio.timeout(1.5):
                                await reply.updated.wait()
                        except TimeoutError:
                            pass
                    continue
                if reply.thought_done or endings >= 2:
                    return
                endings = 2
                await reply.flush_segment()
                await reply.wait_for_thought(END_SECONDS)
                continue

            # Discard unsupported conclusions. A replacement is always written
            # from the last published prefix, never from the rejected draft.
            if not held and not reply.thought_done and guarded(clause.text):
                await reply.wait_while_playing()
                if reply.thought_done:
                    continue
                if fills == len(reply.fillers):
                    held = True
                    await reply.flush_segment()
                    await reply.wait_for_thought(HOLD_SECONDS)
                    continue
                clause = await self._write(reply, reply.fillers[fills])
                fills += 1
                if guarded(clause.text):
                    continue

            await self._publish(reply, clause.text)
            if clause.eos and not reply.thought_done and endings < 2 and len(reply.spoken) < 2500:
                await reply.wait_while_playing()
                if reply.thought_done:
                    endings = 2
                elif endings == 0:
                    endings = 1
                    prefix = reply.fillers[0]
                else:
                    endings = 2
                    await reply.flush_segment()
                    await reply.wait_for_thought(END_SECONDS)
                continue
            if clause.eos or len(reply.spoken) > 2500:
                return
