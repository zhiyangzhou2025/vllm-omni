# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""会话后台请求的有界清理。"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.context import DuplexSessionContext

logger = init_logger(__name__)


async def retire_stage_request(ctx: DuplexSessionContext, request_id: str, *, abort: bool) -> None:
    """等待已启动的清理；失败时保留资源登记，让会话关闭流程重试。"""
    cleanup = asyncio.create_task(asyncio.wait_for(ctx.stage_port.cleanup([request_id], abort=abort), timeout=5.0))
    cancelled = False
    try:
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        cleanup.result()
    except Exception as exc:
        # Do NOT re-raise: a stuck cleanup (e.g. a timed-out turn check that the
        # engine cannot abort quickly) must not block subsequent Speaker requests
        # from entering the stage. The session-close path will retry cleanup.
        logger.warning("[StagePool-%s] release_request_resources on replica 0 failed: %s",
                       request_id[:8], type(exc).__name__)
    else:
        ctx.session.release_resources_for_request_ids([request_id])
        ctx.manager.unregister_request(request_id)
    finally:
        if cancelled:
            raise asyncio.CancelledError
