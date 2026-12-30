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
from .clause_policy import (
    END_SECONDS,
    FILLERS,
    HOLD_SECONDS,
    QUIET_SECONDS,
    TWAIT_RESUME_SECONDS,
    TWAIT_SECONDS,
    estimated_seconds,
    guarded,
)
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
    # Tool mode: set by _run_tool_mode when Thinker decides on a tool call.
    # None = no call (direct answer); dict = call payload.
    # tool_call_event is set once the Thinker's decision is known.
    tool_call: dict[str, object] | None = None
    tool_call_event: asyncio.Event = field(default_factory=asyncio.Event)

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
            # Open output immediately only when Speaker has already drafted a
            # clause during speculation (spoken is non-empty). That way
            # response.created goes out at release with audio right behind it.
            # When nothing is drafted yet, _publish opens output as soon as the
            # first clause lands — still fast but avoids a silent open output.
            if reply.output is None and reply.spoken:
                reply.output = self._open_output()
                reply.first_clause_at = asyncio.get_running_loop().time()
            logger.info(
                "Sophon release via %s: thought_done=%s spoken=%r",
                event.action.name, reply.thought_done, reply.spoken[:40],
            )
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
        language = self._language() if callable(self._language) else self._language
        try:
            await self._stage.think(
                reply.user, reply.history, identity=self._identity,
                on_thought=self._make_thought_emitter(reply), timeout_s=self._timeout_s,
                language=language,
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
        """Tool mode: Thinker and Speaker run concurrently from the start.

        Mirrors gateway.py: Thinker is create_task'd immediately, then Speaker
        starts speaking normally (tool_mode=True suppresses fillers and waits
        silently after the first clause).  If Thinker signals a tool call,
        Speaker breaks and the call is published.  If no call, Speaker finishes
        naturally.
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
                reply.tool_call = None
                reply.tool_call_event.clear()
                reply.spoken = ""  # reset per round so Speaker starts fresh

                call_result: list[dict[str, object] | None] = [None]
                thinker_done = asyncio.Event()

                async def thinker_round() -> None:
                    lang = self._language() if callable(self._language) else self._language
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
                            language=lang,
                        )
                        reply.update(reply.thought, True)
                    except Exception as exc:
                        logger.warning("Sophon Thinker (tool round) failed: %s", type(exc).__name__)
                        reply.update(reply.thought, True)
                    finally:
                        reply.tool_call = call_result[0]
                        reply.tool_call_event.set()
                        thinker_done.set()

                thinker = asyncio.create_task(thinker_round(), name="sophon-thinker-tool")

                # Speaker starts immediately — no filler, tool_mode=True means
                # it will silently wait after the first clause for the Thinker's
                # decision (gateway.py TWAIT path).
                await self._speak(reply, tool_mode=True)

                # Wait for Thinker if Speaker returned before it finished.
                if not thinker_done.is_set():
                    try:
                        await asyncio.wait_for(asyncio.shield(thinker_done.wait()), timeout=self._timeout_s)
                    except TimeoutError:
                        thinker.cancel()
                        await asyncio.gather(thinker, return_exceptions=True)

                call = call_result[0]

                if call is None:
                    # No tool call: Speaker already finished the reply naturally.
                    if self._current is reply and reply.output is not None:
                        await reply.output.finish()
                    return

                # Tool call: Speaker was interrupted.  Finish the open response,
                # then publish the call and wait for the tool result.
                if self._current is reply and reply.output is not None:
                    await reply.output.finish()
                reply.output = None

                filler_response_id: str | None = getattr(reply, "_last_response_id", None)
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
        # Wait for release before opening the output stream, but do NOT block
        # text generation (speak_clause / _write) before this point — that runs
        # freely during speculation so the text is ready the moment we release.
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

    async def _speak(self, reply: _Reply, *, tool_mode: bool = False) -> None:
        empty = fills = endings = 0
        held = False
        prefix = ""
        # In tool sessions guard clauses that imply an unsupported conclusion or
        # contain tool-call markup (gateway.py TOOLNEG + tool_mark patterns).
        has_tools = tool_mode or bool(self._tools())
        for _ in range(80):
            # Early exit: Thinker already decided on a tool call while we were
            # writing the previous clause (gateway.py inner loop st["calls"] check).
            if tool_mode and reply.tool_call_event.is_set():
                return

            clause = await self._write(reply, prefix)
            prefix = ""
            if not clause.text.strip():
                if reply.output is None:
                    # Gateway run_reply: the Speaker drafts its opening clause
                    # DURING speculation, re-writing as the Thinker's thought
                    # grows. Never park on release here — that would push the
                    # first real clause write (a full forward pass) to after
                    # release and delay first audio by seconds. _publish still
                    # gates audio on release.
                    if reply.released.is_set() and empty >= 3:
                        raise RuntimeError("Sophon Speaker produced no reply")
                    empty += 1
                    if not reply.thought_done:
                        try:
                            async with asyncio.timeout(0.25):
                                await reply.updated.wait()
                            empty = 0  # thought grew: keep drafting, don't fail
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
            # In tool_mode, never speak a self-written filler (gateway.py:835
            # ``not self.tools``): hold silently and wait for Thinker's decision.
            # has_tools also gates TOOLNEG and tool-markup guards.
            if not held and not reply.thought_done and guarded(clause.text, tools=has_tools):
                await reply.wait_while_playing()
                if reply.thought_done:
                    continue
                if tool_mode or fills == len(reply.fillers):
                    held = True
                    await reply.flush_segment()
                    await reply.wait_for_thought(HOLD_SECONDS)
                    if tool_mode and reply.tool_call_event.is_set():
                        return
                    continue
                clause = await self._write(reply, reply.fillers[fills])
                fills += 1
                if guarded(clause.text, tools=has_tools):
                    continue

            await self._publish(reply, clause.text)

            # TWAIT path (gateway.py:871-889): after the first clause that ends
            # on a phrase boundary (or when a call already arrived), wait
            # silently while the opening plays out, then resume speaking.
            # Only fires once per turn (tool_mode cleared afterwards).
            if (tool_mode
                    and reply.output is not None
                    and not reply.thought_done
                    and (reply.tool_call_event.is_set()
                         or reply.spoken.rstrip()[-1:] in "，。！？；：…,.!?;:")):
                tool_mode = False  # TWAIT fires only once per turn
                await reply.flush_segment()
                # Playback-aware wait: resume when audio buffer drains to
                # TWAIT_RESUME_SECONDS (gateway.py LEAD-TQUIET = 0.9s), or
                # when Thinker decides, whichever comes first.
                loop = asyncio.get_running_loop()
                est_end = reply.first_clause_at + estimated_seconds(reply.spoken)
                deadline = loop.time() + TWAIT_SECONDS
                while (not reply.thought_done
                       and not reply.tool_call_event.is_set()
                       and loop.time() < deadline):
                    remaining = max(
                        reply.output.remaining_seconds,
                        est_end - loop.time(),
                    )
                    if remaining <= TWAIT_RESUME_SECONDS:
                        break
                    await reply.wait_for_thought(min(0.05, max(0.01, remaining - TWAIT_RESUME_SECONDS)))
                if reply.tool_call_event.is_set():
                    return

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
