# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-owned, single-stage generation with no public output projection."""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.contracts import (
    DuplexStageRequestContext,
    DuplexStageSubmission,
    duplex_resource_request_id,
)

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.session.context import DuplexSessionContext

logger = init_logger(__name__)
_CLEANUP_TIMEOUT_S = 5.0


@dataclass
class _Request:
    context: DuplexStageRequestContext
    task: asyncio.Task[None]
    completion: asyncio.Future[BaseException | None]
    on_output: Callable[[RequestOutput], bool]
    finished: bool = False


class SessionPrivateStages:
    def __init__(self, ctx: DuplexSessionContext, tasks: set[asyncio.Task[None]]) -> None:
        self._ctx = ctx
        self._tasks = tasks
        self._requests: dict[str, _Request] = {}

    def start(
        self,
        *,
        stage_id: int,
        prompt: Mapping[str, object],
        sampling_params: object,
        timeout_s: float,
        on_output: Callable[[RequestOutput], bool],
    ) -> asyncio.Task[None]:
        """Start under the current fence. A synchronous callback returns True to stop early.

        The caller observes the task result and can cancel just this request. Output
        callbacks run on the orchestrator loop, even if submit is still returning.
        They must not block or publish events. The task finishes after stage cleanup.
        """
        ctx = self._ctx
        session = ctx.session
        if not 0 <= stage_id < ctx.stage_port.stage_count or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid private stage or deadline")
        sampling = list(ctx.manager.sampling_params_for(session))
        sampling[stage_id] = sampling_params
        fence = session.fence
        context = DuplexStageRequestContext(
            request_id=duplex_resource_request_id(fence, f"private-{uuid.uuid4().hex}"),
            session_id=session.session_id,
            fence=fence,
            stage_id=stage_id,
            final_stage_id=stage_id,
            config_generation=session.config_generation,
            sampling_params=tuple(sampling),
            private_output=True,
        )
        if not self._is_current(context):
            raise RuntimeError("Cannot start private generation on a closing session")
        submission = DuplexStageSubmission(context, prompt, already_submitted=False, resumable=False)
        task = asyncio.create_task(self._run(submission, timeout_s, on_output), name="duplex-private-stage")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _is_current(self, context: DuplexStageRequestContext) -> bool:
        session = self._ctx.session
        return (
            not self._ctx.run.closing
            and session.state == DuplexSessionState.OPEN
            and session.fence == context.fence
            and session.config_generation == context.config_generation
        )

    def _accepting(self, request_id: str, stage_id: int, fence: DuplexFence) -> _Request | None:
        request = self._requests.get(request_id)
        if request is None or request.completion.done() or request.task.cancelling():
            return None
        if request.context.fence != fence or request.context.stage_id != stage_id:
            return None
        if not self._is_current(request.context):
            request.completion.cancel()
            return None
        return request

    def on_output(self, request_id: str, stage_id: int, fence: DuplexFence, output: RequestOutput) -> None:
        request = self._accepting(request_id, stage_id, fence)
        if request is None:
            return
        request.finished = output.finished
        try:
            stop = request.on_output(output)
        except Exception as exc:
            request.completion.set_result(exc)
        else:
            if stop or request.finished:
                request.completion.set_result(None)

    def on_error(self, request_id: str, stage_id: int, fence: DuplexFence, exc: BaseException) -> None:
        request = self._accepting(request_id, stage_id, fence)
        if request is not None:
            request.completion.set_result(exc)

    async def _run(
        self,
        submission: DuplexStageSubmission,
        timeout_s: float,
        on_output: Callable[[RequestOutput], bool],
    ) -> None:
        ctx = self._ctx
        context = submission.context
        if not self._is_current(context):
            raise asyncio.CancelledError
        session = ctx.session
        request_id = context.request_id
        key = (context.stage_id, request_id)
        task = asyncio.current_task()
        assert task is not None
        request = _Request(context, task, asyncio.get_running_loop().create_future(), on_output)
        session.reserve_stage_request(context.stage_id, request_id, fence=context.fence)
        self._requests[request_id] = request
        try:
            ctx.stage_port.ensure_request(context)
            ctx.manager.register_request(request_id, context.session_id)
            session.request_resources[key].submitted = True
            async with asyncio.timeout(timeout_s):
                result = await ctx.stage_port.submit(submission)
                if (result.stage_id, result.request_id) != key:
                    raise RuntimeError("Private stage submission returned a mismatched identity")
                if not self._is_current(context):
                    raise asyncio.CancelledError
                error = await request.completion
                if error is not None:
                    raise error
                if not self._is_current(context):
                    raise asyncio.CancelledError
        finally:
            self._requests.pop(request_id)
            if key in session.request_resources:
                await self._retire(key, abort=not request.finished)

    async def _retire(self, key: tuple[int, str], *, abort: bool) -> None:
        ctx = self._ctx
        _, request_id = key
        cleanup = asyncio.create_task(
            asyncio.wait_for(ctx.stage_port.cleanup([request_id], abort=abort), timeout=_CLEANUP_TIMEOUT_S)
        )
        cancelled = False
        try:
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            cleanup.result()
        except Exception as exc:
            # Retain ownership for session teardown to retry.
            logger.warning("Duplex private stage cleanup failed: %s", type(exc).__name__)
            raise
        else:
            ctx.session.request_resources.pop(key, None)
            ctx.manager.unregister_request(request_id)
        finally:
            if cancelled:
                raise asyncio.CancelledError
