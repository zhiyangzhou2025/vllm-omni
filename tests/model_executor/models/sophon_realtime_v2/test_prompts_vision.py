# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vision-path tests for the Sophon prompt builder (U18)."""

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.duplex.prompts import (
    SophonPromptBuilder,
    SpokenTurn,
    UserTurn,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DATA_URL = "data:image/jpeg;base64,/9j/4AAQSkZJRgAB"


def _render_content(content):
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part.get("type") == "text":
            parts.append(part["text"])
        elif part.get("type") == "image_url":
            parts.append(f"IMAGE:{part['image_url']['url']}")
    return "\n".join(parts)


class _Tokenizer:
    unk_token_id = 1

    def convert_tokens_to_ids(self, token):
        assert token == "<|audio|>"
        return 3

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return "\n".join(_render_content(m["content"]) for m in messages)


@pytest.fixture
def builder():
    tokenizer = _Tokenizer()
    return SophonPromptBuilder(tokenizer, "cowork template"), tokenizer


def test_image_rides_with_current_user_turn(builder):
    prompts, tokenizer = builder
    prompt = prompts.thinker(UserTurn(text="What is this?", image=_DATA_URL), ())
    user = tokenizer.messages[-1]
    assert user["role"] == "user"
    assert user["content"] == [
        {"type": "image_url", "image_url": {"url": _DATA_URL}},
        {"type": "text", "text": "What is this?"},
    ]
    assert prompt["multi_modal_data"]["image"] == [_DATA_URL]
    assert "multi_modal_data" not in prompt or "audio" not in prompt["multi_modal_data"]


def test_raw_base64_image_is_normalized_to_data_url(builder):
    prompts, tokenizer = builder
    raw = "/9j/4AAQSkZJRgABAAAABQIAAAAA"
    prompts.thinker(UserTurn(text="?", image=raw), ())
    url = tokenizer.messages[-1]["content"][0]["image_url"]["url"]
    assert url == "data:image/jpeg;base64," + raw


def test_history_user_turns_strip_their_images(builder):
    prompts, tokenizer = builder
    turn = SpokenTurn(UserTurn(text="Old question", image=_DATA_URL), "Old answer")
    prompts.thinker(UserTurn(text="New question"), (turn,))
    history_user = tokenizer.messages[0]
    current_user = tokenizer.messages[-1]
    assert history_user["role"] == "user"
    assert history_user["content"] == "Old question"
    assert current_user["content"] == "New question"
    # History image never reaches the multimodal payload.
    assert "multi_modal_data" not in tokenizer.kwargs


def test_audio_and_image_share_one_user_content(builder):
    prompts, tokenizer = builder
    pcm = np.zeros(320, dtype=np.float32)
    prompt = prompts.thinker(UserTurn(pcm, "and describe it", image=_DATA_URL), ())
    user = tokenizer.messages[-1]["content"]
    assert [p["type"] for p in user] == ["image_url", "text", "text"]
    assert user[1]["text"] == "<|audio|>"
    assert user[2]["text"] == "and describe it"
    # Audio still lands in the multimodal payload next to the image.
    [(audio, rate)] = prompt["multi_modal_data"]["audio"]
    assert audio is pcm and rate == 16000
    assert prompt["multi_modal_data"]["image"] == [_DATA_URL]


def test_speaker_also_carries_the_current_image(builder):
    prompts, tokenizer = builder
    prompts.speaker(
        UserTurn(text="?", image=_DATA_URL),
        (),
        instructions="Instructions",
        thought="Done",
        thought_finished=True,
        spoken=" Answer",
    )
    user = tokenizer.messages[1]
    assert user["content"][0] == {"type": "image_url", "image_url": {"url": _DATA_URL}}
