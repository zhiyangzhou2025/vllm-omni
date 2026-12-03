# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 1 sampling never draws a voice row, and only a last window may end a turn."""

from types import SimpleNamespace

import torch

from vllm_omni.model_executor.models.qwen3_omni_duplex.qwen3_omni_duplex import (
    Qwen3OmniDuplexForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import CLONE_SPEAKER_ID

# ``talker_config.codec_eos_token_id``, read from the checkpoint at runtime.
CODEC_EOS_TOKEN_ID = 2150
VOCAB = CODEC_EOS_TOKEN_ID + 10
# The deployed merged checkpoint's ``talker.model.codec_embedding`` size and the
# speaker rows its ``talker_config.speaker_id`` declares. It names no ``clone``.
VOICE_VOCAB = 3072
VOICE_ROWS = {"chelsie": 2301, "ethan": 2302, "aiden": 2303}
VOICE_ROW_IDS = [CLONE_SPEAKER_ID, *VOICE_ROWS.values()]


class _Talker(Qwen3OmniDuplexForConditionalGeneration):
    def __init__(self, speaker_id: dict[str, int] | None = None) -> None:
        self.model_stage = "talker"
        fields: dict[str, object] = {"codec_eos_token_id": CODEC_EOS_TOKEN_ID}
        if speaker_id is not None:
            fields["speaker_id"] = speaker_id
        self.talker_config = SimpleNamespace(**fields)


def _row(*, final_window: bool, row_idx: int = 0) -> SimpleNamespace:
    # The runner builds these from the request's duplex payload; only the
    # final-window flag matters to the frame budget.
    return SimpleNamespace(row_idx=row_idx, request_id="req", payload={"final_window": final_window})


def test_a_window_the_thinker_followed_with_more_audio_cannot_end_the_turn() -> None:
    logits = torch.full((1, VOCAB), 5.0)

    _Talker().prepare_duplex_sampling(logits, None, (_row(final_window=False),))

    assert logits[0, CODEC_EOS_TOKEN_ID] == float("-inf")
    # Nothing else is a protocol token on this stage, so nothing else is masked.
    assert int(torch.isfinite(logits[0]).sum()) == VOCAB - 1


def test_the_last_window_of_a_turn_keeps_its_stop_token() -> None:
    logits = torch.full((1, VOCAB), 5.0)

    _Talker().prepare_duplex_sampling(logits, None, (_row(final_window=True),))

    assert bool(torch.isfinite(logits).all())


def test_each_row_is_judged_on_its_own_window() -> None:
    logits = torch.full((2, VOCAB), 5.0)

    _Talker().prepare_duplex_sampling(
        logits,
        None,
        (_row(final_window=False, row_idx=0), _row(final_window=True, row_idx=1)),
    )

    assert logits[0, CODEC_EOS_TOKEN_ID] == float("-inf")
    assert logits[1, CODEC_EOS_TOKEN_ID] == 5.0


def test_a_row_without_a_duplex_payload_keeps_its_stop_token() -> None:
    logits = torch.full((1, VOCAB), 5.0)

    # Turn-based serving reaches the same hook with no window to pace.
    _Talker().prepare_duplex_sampling(logits, None, (SimpleNamespace(row_idx=0, request_id="req", payload=None),))

    assert bool(torch.isfinite(logits).all())


def test_every_registered_voice_row_is_never_drawn_as_a_codec_token() -> None:
    logits = torch.full((1, VOICE_VOCAB), 5.0)

    _Talker(VOICE_ROWS).prepare_duplex_sampling(logits, None, (_row(final_window=False),))

    # A voice row is input the Talker conditions on, never a frame it draws.
    assert logits[0, VOICE_ROW_IDS].tolist() == [float("-inf")] * len(VOICE_ROW_IDS)
    assert logits[0, CODEC_EOS_TOKEN_ID] == float("-inf")
    assert int(torch.isfinite(logits[0]).sum()) == VOICE_VOCAB - len(VOICE_ROW_IDS) - 1


def test_the_last_window_still_never_draws_a_voice_row() -> None:
    logits = torch.full((1, VOICE_VOCAB), 5.0)

    _Talker(VOICE_ROWS).prepare_duplex_sampling(logits, None, (_row(final_window=True),))

    assert logits[0, VOICE_ROW_IDS].tolist() == [float("-inf")] * len(VOICE_ROW_IDS)
    assert logits[0, CODEC_EOS_TOKEN_ID] == 5.0


def test_the_clone_row_is_reserved_without_a_speaker_table_naming_it() -> None:
    # ``clone`` is a protocol constant, not something a checkpoint has to
    # declare: the training side keeps row 2300 as its zero row regardless.
    logits = torch.full((1, VOICE_VOCAB), 5.0)

    _Talker(VOICE_ROWS).prepare_duplex_sampling(logits, None, (_row(final_window=True),))

    assert logits[0, CLONE_SPEAKER_ID] == float("-inf")


def test_a_voice_row_outside_the_vocabulary_is_not_masked() -> None:
    # A table that declares a row this codec head does not have cannot reserve it.
    logits = torch.full((1, CLONE_SPEAKER_ID), 5.0)

    _Talker({**VOICE_ROWS, "broken": CLONE_SPEAKER_ID + 5000}).prepare_duplex_sampling(
        logits, None, (_row(final_window=True),)
    )

    assert bool(torch.isfinite(logits).all())


def test_a_row_without_a_window_still_never_draws_a_voice_row() -> None:
    logits = torch.full((1, VOICE_VOCAB), 5.0)

    _Talker(VOICE_ROWS).prepare_duplex_sampling(
        logits, None, (SimpleNamespace(row_idx=0, request_id="req", payload=None),)
    )

    assert logits[0, VOICE_ROW_IDS].tolist() == [float("-inf")] * len(VOICE_ROW_IDS)
    # The stop token is a window question, and this row has no window.
    assert logits[0, CODEC_EOS_TOKEN_ID] == 5.0


def test_the_talker_never_runs_the_thinker_window_constraint() -> None:
    stage = _Talker()
    # The Thinker's constraint reads _stage0_windows, which only the thinker
    # stage builds, and it masks every token outside the current phase.
    assert not hasattr(stage, "_stage0_windows")

    logits = torch.full((1, VOCAB), 5.0)
    stage.prepare_duplex_sampling(logits, None, (_row(final_window=True),))

    assert bool(torch.isfinite(logits).all())


def test_the_talker_leaves_the_draw_to_the_runner() -> None:
    stage = _Talker()
    # The stage module the parent would forward to. The real one is
    # Qwen3OmniMoeTalkerForConditionalGeneration, which implements no sampler,
    # so forwarding raises instead of drawing.
    stage.model = SimpleNamespace()

    # prefer_model_sampler is set so the runner calls prepare_duplex_sampling,
    # not because this stage draws. None is the runner's contract for declining,
    # and it then samples the layer-0 codec id from the masked logits itself.
    assert stage.sample(torch.full((1, VOCAB), 5.0), None) is None
