# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from dataclasses import replace

import pytest

from tests.engine.test_duplex_orchestrator import SESSION_ID, _build, _open, _submit
from vllm_omni.engine.duplex.commands import AudioWritten
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import AudioDelta, ReceiptedAudioDelta, SessionCreated, SessionUpdated

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_write_receipts_are_ordered_deduplicated_and_response_scoped():
    orch, _, rpc, _ = _build()
    buffer = DuplexOutputBuffer(max_bytes=65536, max_events=16)
    try:
        assert (await _open(orch, rpc, output_buffer=buffer)).ok
        assert isinstance(await asyncio.wait_for(buffer.get(), 2), SessionCreated)
        assert isinstance(await asyncio.wait_for(buffer.get(), 2), SessionUpdated)
        runner = orch.session_manager.runners[SESSION_ID]
        bound = runner.out.write_receipts
        seen = []
        original = AudioDelta(response_id="old", delta="AAAAAA==", sample_rate_hz=24000)
        runner.out.emit_events([original])
        assert type(await asyncio.wait_for(buffer.get(), 2)) is AudioDelta
        bound.bind("old", seen.append)
        runner.out.emit_events([original, replace(original, sample_rate_hz=16000), original])
        first = await asyncio.wait_for(buffer.get(), 2)
        assert isinstance(first, ReceiptedAudioDelta) and first.write_sequence == 1
        assert type(await asyncio.wait_for(buffer.get(), 2)) is AudioDelta
        third = await asyncio.wait_for(buffer.get(), 2)
        assert isinstance(third, ReceiptedAudioDelta)
        assert third.write_sequence == third.write_samples == 2
        assert third.to_realtime() == original.to_realtime()
        receipt = AudioWritten(response_id="old", epoch=runner.session.epoch, sequence=2, samples=2, sent_at=2)
        # 第一个块可以被丢弃；后续块只计自己的样本数。
        for command in (receipt, receipt, replace(receipt, sequence=1), replace(receipt, sequence=3)):
            await _submit(orch, command)
        assert seen == [receipt]

        bound.bind("new", seen.append)
        runner.out.emit_events([replace(original, response_id="new")])
        current = await asyncio.wait_for(buffer.get(), 2)
        assert isinstance(current, ReceiptedAudioDelta) and current.write_sequence == 1
        next_receipt = replace(receipt, response_id="new", sequence=1)
        await _submit(orch, replace(receipt, sequence=1))
        await _submit(orch, next_receipt, session_id="closed-session")
        await _submit(orch, next_receipt)
        assert seen == [receipt, next_receipt]

        runner.out.emit_events([replace(original, response_id="new")])
        assert isinstance(await asyncio.wait_for(buffer.get(), 2), ReceiptedAudioDelta)
        runner.session.epoch += 1
        await _submit(orch, replace(next_receipt, sequence=2))
        assert seen == [receipt, next_receipt]
        bound.retire("new")
        assert not bound.bound
    finally:
        await orch.session_manager.shutdown()
