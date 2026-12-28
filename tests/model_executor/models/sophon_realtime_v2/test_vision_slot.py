# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.pcm_controller import (
    VisionSlot,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _slot(now=0.0, ttl=10.0):
    t = [now]
    return VisionSlot(ttl_s=ttl, clock=lambda: t[0]), t


def test_empty_slot_returns_none():
    slot, _ = _slot()
    assert slot.current() is None


def test_note_data_url_stored_and_returned():
    slot, t = _slot(now=0.0)
    url = "data:image/jpeg;base64,/9j/4AAQ"
    slot.note(url)
    t[0] = 5.0
    assert slot.current() == url


def test_raw_base64_stored_verbatim():
    slot, t = _slot(now=0.0)
    raw = "/9j/4AAQSkZJRgAB"
    slot.note(raw)
    t[0] = 1.0
    assert slot.current() == raw


def test_ttl_exact_boundary_still_valid():
    slot, t = _slot(now=0.0, ttl=10.0)
    slot.note("data:image/jpeg;base64,abc")
    t[0] = 10.0 - 1e-9
    assert slot.current() is not None


def test_ttl_expired_returns_none():
    slot, t = _slot(now=0.0, ttl=10.0)
    slot.note("data:image/jpeg;base64,abc")
    t[0] = 10.0 + 0.001
    assert slot.current() is None


def test_note_none_clears_immediately():
    slot, t = _slot(now=0.0)
    slot.note("data:image/jpeg;base64,abc")
    slot.note(None)
    t[0] = 1.0
    assert slot.current() is None


def test_second_note_replaces_first():
    slot, t = _slot(now=0.0)
    slot.note("data:image/jpeg;base64,first")
    t[0] = 3.0
    slot.note("data:image/jpeg;base64,second")
    t[0] = 8.0
    assert slot.current() == "data:image/jpeg;base64,second"


def test_refresh_extends_ttl():
    slot, t = _slot(now=0.0, ttl=10.0)
    url = "data:image/jpeg;base64,abc"
    slot.note(url)
    t[0] = 9.0
    slot.note(url)       # re-note same URL refreshes the timestamp
    t[0] = 18.0          # would have expired without refresh
    assert slot.current() == url


def test_expired_then_new_note_visible():
    slot, t = _slot(now=0.0, ttl=10.0)
    slot.note("data:image/jpeg;base64,old")
    t[0] = 15.0
    new_url = "data:image/jpeg;base64,new"
    slot.note(new_url)
    t[0] = 16.0
    assert slot.current() == new_url
