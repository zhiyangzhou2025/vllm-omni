# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""会话拥有的双阶段增量文本请求：独立入口、连接器解码和有序收尾。"""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.contracts import (
    DuplexStageRequestContext,
    DuplexStageSubmission,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.session.stage_cleanup import retire_stage_request

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.session.context import DuplexSessionContext


class SessionTextStreams:
    def __init__(self, ctx: DuplexSessionContext, tasks: set[asyncio.Task[None]]) -> None:
        self._ctx = ctx
        self._tasks = tasks
        self._active: dict[str, TextStream] = {}

    def open(self, *, stage_id: int, timeout_s: float, on_output: Callable[[RequestOutput], None]) -> TextStream:
        """固定本次回复的身份；有首包后才登记请求和启动后台任务。"""
        if not 0 <= stage_id < self._ctx.stage_port.stage_count - 1 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid text stream entry or deadline")
        session = self._ctx.session
        context = DuplexStageRequestContext(
            request_id=duplex_resource_request_id(session.fence, f"text-{uuid.uuid4().hex}"),
            session_id=session.session_id,
            fence=session.fence,
            stage_id=stage_id,
            final_stage_id=stage_id + 1,
            config_generation=session.config_generation,
            sampling_params=self._ctx.manager.sampling_params_for(session),
            text_stream_output=True,
        )
        return TextStream(self, context, timeout_s, on_output)

    def on_output(self, request_id: str, stage_id: int, fence: DuplexFence, output: RequestOutput) -> None:
        stream = self._active.get(request_id)
        if stream is not None and output.request_id == request_id and stream.accepts(stage_id, fence):
            stream.receive(stage_id, output)

    def on_error(self, request_id: str, stage_id: int, fence: DuplexFence, exc: BaseException) -> None:
        stream = self._active.get(request_id)
        if stream is not None and stream.accepts(stage_id, fence):
            stream.fail(exc)


class TextStream:
    """单写者。所有 worker 写操作都由同一个任务执行，取消不会与清理并行。"""

    def __init__(
        self,
        owner: SessionTextStreams,
        context: DuplexStageRequestContext,
        timeout_s: float,
        on_output: Callable[[RequestOutput], None],
    ) -> None:
        self._owner = owner
        self._context = context
        self._timeout_s = timeout_s
        self._on_output = on_output
        self._task: asyncio.Task[None] | None = None
        self._writes: asyncio.Queue[tuple[list[int], bool] | None] = asyncio.Queue()
        self._ready = asyncio.Event()
        self._finished: set[int] = set()
        self._error: BaseException | None = None
        self._final = self._aborted = False

    def _check(self) -> None:
        ctx = self._owner._ctx
        if (
            self._aborted
            or ctx.run.closing
            or ctx.session.state != DuplexSessionState.OPEN
            or ctx.session.fence != self._context.fence
            or ctx.session.config_generation != self._context.config_generation
        ):
            raise asyncio.CancelledError
        if self._error is not None:
            raise self._error

    def accepts(self, stage_id: int, fence: DuplexFence) -> bool:
        if fence != self._context.fence or stage_id not in (self._context.stage_id, self._context.final_stage_id):
            return False
        if (
            stage_id in self._finished
            or self._error is not None
            or self._aborted
            or (self._task is not None and self._task.cancelling())
        ):
            return False
        try:
            self._check()
        except asyncio.CancelledError:
            self.abort()
            return False
        return True

    def fail(self, exc: BaseException) -> None:
        self._error = exc
        self._writes.put_nowait(None)

    def receive(self, stage_id: int, output: RequestOutput) -> None:
        if output.finished and not self._final:
            self.fail(RuntimeError("Text stream ended before final input"))
            return
        if stage_id == self._context.final_stage_id:
            try:
                self._on_output(output)
            except Exception as exc:
                self.fail(exc)
                return
        if output.finished:
            self._finished.add(stage_id)
            # 连接器让解码器的末包可能先于入口的终态到达。
            if len(self._finished) == 2:
                self._writes.put_nowait(None)

    async def start(self, prompt: Mapping[str, object], *, final: bool) -> None:
        self._check()
        if self._task is not None:
            raise RuntimeError("Text stream already started")
        self._final = final
        self._task = asyncio.create_task(self._run(prompt), name="duplex-text-stream")
        self._owner._tasks.add(self._task)
        self._task.add_done_callback(self._done)
        await self._wait_write()

    def _done(self, task: asyncio.Task[None]) -> None:
        self._owner._tasks.discard(task)
        if not task.cancelled():
            task.exception()  # 写者可能还在生成下一句，下一次写或排空时重新抛出。
        self._ready.set()

    async def append(self, token_ids: list[int], *, final: bool) -> None:
        self._check()
        if self._task is None or self._final:
            raise RuntimeError("Text stream is not accepting input")
        self._final = final
        self._ready.clear()
        self._writes.put_nowait((list(token_ids), final))
        await self._wait_write()

    async def _wait_write(self) -> None:
        assert self._task is not None
        try:
            if not self._task.done():
                await self._ready.wait()
            if self._task.done():
                self._task.result()
            elif self._error is not None:
                await asyncio.shield(self._task)
            self._check()
        except asyncio.CancelledError:
            self.abort()
            raise

    async def drain(self) -> None:
        if self._task is None or not self._final:
            raise RuntimeError("Text stream needs final input before drain")
        try:
            await asyncio.shield(self._task)
            self._check()
        except asyncio.CancelledError:
            self.abort()
            raise

    def abort(self) -> None:
        if self._aborted:
            return
        self._aborted = True
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def _run(self, prompt: Mapping[str, object]) -> None:
        self._check()
        ctx = self._owner._ctx
        context = self._context
        rid = context.request_id
        ctx.session.reserve_stage_request(context.stage_id, rid, fence=context.fence)
        self._owner._active[rid] = self
        try:
            ctx.stage_port.ensure_request(context)
            ctx.manager.register_request(rid, context.session_id)
            ctx.session.request_resources[context.stage_id, rid].submitted = True
            async with asyncio.timeout(self._timeout_s):
                result = await ctx.stage_port.submit(DuplexStageSubmission(context, prompt, False, resumable=False))
                if (result.stage_id, result.request_id) != (context.stage_id, rid):
                    raise RuntimeError("Text stream submission returned a mismatched identity")
                while True:
                    self._check()
                    self._ready.set()
                    write = await self._writes.get()
                    self._check()
                    if write is None:
                        return
                    tokens, final = write
                    await ctx.stage_port.append_text_input(context, tokens, final=final)
        finally:
            self._owner._active.pop(rid)
            if (context.stage_id, rid) in ctx.session.request_resources:
                await retire_stage_request(ctx, rid, abort=len(self._finished) != 2)
