# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex plugin for the Qwen3-Omni-Duplex Stage 0 Thinker."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import (
    FUNCTION_CALL_INTERRUPT_POLICY_KEY,
    DuplexCapabilities,
    DuplexSessionConfig,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputAction,
    DuplexOutputDecision,
    ToolCallAbandonReason,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexFunctionOutput,
    DuplexModelPlugin,
    DuplexModelSessionState,
    DuplexRuntimeConfigError,
)
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.model_executor.models.qwen3_omni_duplex.audio_window import extract_audio_features
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.data_plane import (
    FUNCTION_CALL_KEY,
    FUNCTION_CANCEL_KEY,
    SYSTEM2_LAUNCH,
    Qwen3OmniDuplexDataPlane,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.input import (
    SYSTEM_ITEMS_KEY,
    SystemItem,
    SystemPrefix,
    build_system_prefix,
    load_system_items,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.sampling import (
    CONTROL_LOGIT_BIAS_KEY,
    MAX_GENERATED_TOKENS_PER_WINDOW,
    window_decision,
    window_token_ids,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.session import (
    Qwen3OmniDuplexSessionState,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.duplex.talker_row import SYSTEM_AUDIO_SPANS_KEY
from vllm_omni.model_executor.models.qwen3_omni_duplex.stage0 import (
    AUDIO_WINDOW_PROMPT_TOKENS,
    INPUT_SAMPLE_RATE_HZ,
    INPUT_SAMPLES_PER_UNIT,
    TOOL_BLOCK_END,
    TOOL_BLOCK_NEWLINE,
    TOOL_BLOCK_START,
    UNIT_DURATION_MS,
    build_audio_window_prompt,
)
from vllm_omni.model_executor.models.qwen3_omni_duplex.tokens import (
    CLONE_SPEAKER_NAME,
    DUPLEX_TOKENS,
)
from vllm_omni.utils.speakers import (
    get_supported_speakers_from_hf_config,
    validate_requested_speaker,
)

if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray
    from transformers import PreTrainedTokenizerBase
    from vllm.config import ModelConfig

    from vllm_omni.engine.duplex.session.tool_calls import ToolCallAbandonment

logger = init_logger(__name__)

PLUGIN_ID = "qwen3_omni_duplex"
# A System 2 result enters the Thinker's context in the reference runtime's form.
TOOL_BLOCK_TEMPLATE = "<|im_start|>tool\n{content}<|im_end|>\n"
_SYSTEM2_KEY = "_qwen3_duplex_system2"
_SYSTEM2_SUBMITTED_KEY = "_qwen3_duplex_system2_submitted"
_SYNTHETIC_WINDOW_KEY = "_qwen3_duplex_synthetic_window"
_MAX_QUEUED_RESULTS = 8
_MAX_QUEUED_TOOL_TOKENS = 2048
_MAX_RESULT_CHARS = 4000
_SYSTEM_AUDIO_STATE_KEY = "_qwen3_duplex_system_audio_state"
# The session's system prompt, wrapped in the chat template. A client that sets
# no instructions gets the reference runtime's prompt.
DEFAULT_INSTRUCTIONS = "Streaming Omni Conversation."
SYSTEM_PREFIX_TEMPLATE = "<|im_start|>system\n{instructions}<|im_end|>\n"
# ``<|unit_end|>`` ends every window, for listen and speak alike. Neither
# ``<|listen|>`` nor ``<|turn_eos|>`` stops the request: the protocol samples
# one of them and then constrains the next step to ``<|unit_end|>``.
WINDOW_STOP_TOKEN_IDS = (DUPLEX_TOKENS.unit_end,)


class _System2Result(TypedDict):
    index: int
    token_ids: list[int]
    final: bool


class _System2(TypedDict):
    call_id: str
    next_index: int
    results: list[_System2Result]
    reset: bool
    launch_window: int


def _system2(runtime: Mapping[str, object]) -> _System2 | None:
    return cast(_System2 | None, runtime.get(_SYSTEM2_KEY))


def _modalities(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    return tuple(str(item).lower() for item in values)


def _modality_set(values: object) -> frozenset[str]:
    return frozenset(_modalities(values))


def _effective_instructions(value: object) -> str:
    # An omitted field, null, and an empty string all mean the default sentence.
    if isinstance(value, str) and value:
        return value
    return DEFAULT_INSTRUCTIONS


class Qwen3OmniDuplexPlugin(DuplexModelPlugin):
    """Serve Stage 0 as one resumable request of exact audio windows."""

    plugin_id = PLUGIN_ID
    private_runtime_config_keys = frozenset({_SYSTEM2_KEY, _SYSTEM2_SUBMITTED_KEY})
    silence_continuation_samples = INPUT_SAMPLES_PER_UNIT
    silence_continuation_sample_rate_hz = INPUT_SAMPLE_RATE_HZ
    # Stage 0's text reaches the client even when a later stage is the final one.
    projects_intermediate_outputs = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        # The data plane holds per-session state, so each plugin instance owns one.
        encode_audio = args[0] if args else kwargs.get("encode_audio")
        self.data_plane = Qwen3OmniDuplexDataPlane(encode_audio)
        self.data_plane.on_close_session = self._close_session
        self._request_session_keys: dict[str, str] = {}
        # The system prefix is staged until the stage accepts the first append, so
        # a rejected append does not consume it.
        self._pending_prefix: dict[str, tuple[int, ...]] = {}
        self._submitted_prefix: dict[str, tuple[int, ...]] = {}
        self._pending_system_audio: dict[str, Qwen3OmniDuplexSessionState] = {}
        # A speak turn's output modalities, snapshotted when its first window
        # closes. ``None`` means no turn is open. The live session value can
        # change while the turn's later windows are still being generated, so
        # those windows read this snapshot rather than the attribute below.
        self._speak_turn_modalities: dict[str, tuple[str, ...]] = {}
        # Kept so a session update before the first window can re-encode the prefix.
        self._instructions_model_config: ModelConfig | None = None
        self._tokenizers: dict[str, PreTrainedTokenizerBase] = {}
        # The checkpoint's voices, loaded once from the stage-0 model config.
        # ``None`` means "not attempted".
        self._supported_speakers: set[str] | None = None

    def configure_pipeline(self, pipeline_config: object) -> None:
        stages = getattr(pipeline_config, "stages", ()) or ()
        code2wav = next((stage.stage_id for stage in stages if getattr(stage, "model_stage", None) == "code2wav"), None)
        self.data_plane.set_audio_stage(code2wav)

    def validate_client_extra_body(self, extra_body: object) -> None:
        super().validate_client_extra_body(extra_body)
        if not isinstance(extra_body, Mapping):
            return
        if extra_body.get(FUNCTION_CALL_INTERRUPT_POLICY_KEY) == "keep":
            raise DuplexRuntimeConfigError(
                "Qwen3-Omni-Duplex cannot keep a System 2 call after its Thinker request is retired",
                code="unsupported_function_call_interrupt_policy",
            )
        if CONTROL_LOGIT_BIAS_KEY not in extra_body:
            return
        bias = extra_body[CONTROL_LOGIT_BIAS_KEY]
        if not isinstance(bias, dict) or any(
            name not in {"listen", "launch", "cancel"} or type(value) not in (int, float) or not -100 <= value <= 100
            for name, value in bias.items()
        ):
            raise DuplexRuntimeConfigError(
                "control_logit_bias requires listen/launch/cancel biases between -100 and 100",
                code="invalid_control_logit_bias",
            )

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        del runtime_config
        # One append is one window. Decoding runs until the window closes, which
        # the protocol tokens signal, or until the window budget runs out.
        # The window budget belongs to Stage 0. A later stage keeps its own
        # max_tokens; only the output kind is shared, because the session is one
        # resumable request and CUMULATIVE would repeat every window's output.
        configured = []
        for index, default in enumerate(defaults):
            if not isinstance(default, SamplingParams):
                configured.append(default)
                continue
            params = default.clone()
            params.output_kind = RequestOutputKind.DELTA
            if index == 0:
                params.max_tokens = MAX_GENERATED_TOKENS_PER_WINDOW
                params.stop_token_ids = list(WINDOW_STOP_TOKEN_IDS)
            configured.append(params)
        return tuple(configured)

    def prepare_prompt_config(
        self, config: dict[str, object], *, state: DuplexModelSessionState, payload: dict[str, object]
    ) -> dict[str, object]:
        if isinstance(state, Qwen3OmniDuplexSessionState) and state.system_audio_features:
            return {**config, _SYSTEM_AUDIO_STATE_KEY: state}
        return config

    def silence_unit_payload(self) -> dict[str, object]:
        # The shared channel removes its own bookkeeping marker before planning.
        # This model-local marker survives long enough to keep tool results queued.
        return {**super().silence_unit_payload(), _SYNTHETIC_WINDOW_KEY: True}

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del sampling_params
        decode_pcm_f32le_payload(
            payload,
            sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            exact_samples=INPUT_SAMPLES_PER_UNIT,
            model="Qwen3-Omni-Duplex",
        )
        extra = session_config.get("extra_body")
        bias = extra.get(CONTROL_LOGIT_BIAS_KEY) if isinstance(extra, Mapping) else None
        if bias or (isinstance(payload, Mapping) and CONTROL_LOGIT_BIAS_KEY in payload):
            assert isinstance(payload, Mapping)
            window_payload = dict(payload)
            window_payload.pop(CONTROL_LOGIT_BIAS_KEY, None)
            if isinstance(bias, dict) and bias:
                window_payload[CONTROL_LOGIT_BIAS_KEY] = dict(bias)
            payload = window_payload
        # Only the first append carries tokens of its own: the system prefix.
        # Later appends close the previous window with ``<|unit_end|>``, which
        # ``build_audio_window_prompt`` reserves from the sequence number.
        self._request_session_keys[request_id] = str(runtime_config.get("duplex_session_key", request_id))
        prefix = () if request_id in self._submitted_prefix else self._system_prefix_token_ids(runtime_config)
        # Carry one result on a real window. Planning does not consume it.
        system2 = _system2(runtime_config)
        synthetic = isinstance(payload, Mapping) and payload.get(_SYNTHETIC_WINDOW_KEY) is True
        if synthetic:
            assert isinstance(payload, Mapping)
            payload = {key: value for key, value in payload.items() if key != _SYNTHETIC_WINDOW_KEY}
        tool_token_ids: list[int] = []
        submitted: tuple[str, int | None] | None = None
        if system2 is not None and isinstance(payload, Mapping) and not synthetic:
            if system2["reset"]:
                payload = {
                    **payload,
                    "system2_result": "reset",
                    "system2_launch_window": system2["launch_window"],
                }
                submitted = (system2["call_id"], None)
            elif system2["results"]:
                result = system2["results"][0]
                tool_token_ids = result["token_ids"]
                payload = {
                    **payload,
                    "system2_result": "final" if result["final"] else "partial",
                    "system2_launch_window": system2["launch_window"],
                }
                submitted = (system2["call_id"], result["index"])
        audio_state = session_config.get(_SYSTEM_AUDIO_STATE_KEY)
        if _SYSTEM_AUDIO_STATE_KEY in session_config:
            session_config = {key: value for key, value in session_config.items() if key != _SYSTEM_AUDIO_STATE_KEY}
        system_audio = (
            audio_state.system_audio_features if prefix and isinstance(audio_state, Qwen3OmniDuplexSessionState) else ()
        )
        prompt = build_audio_window_prompt(
            request_id=request_id,
            fence=fence,
            session_config=session_config,
            runtime_config={key: value for key, value in runtime_config.items() if key != _SYSTEM2_KEY},
            seq=seq,
            turn_seq=turn_seq,
            payload=payload,
            final=final,
            prefix_token_ids=prefix,
            tool_token_ids=tool_token_ids,
            system_audio_features=system_audio,
        )
        if system_audio and isinstance(audio_state, Qwen3OmniDuplexSessionState):
            self._pending_system_audio[request_id] = audio_state
        else:
            self._pending_system_audio.pop(request_id, None)
        if submitted is not None:
            prompt[_SYSTEM2_SUBMITTED_KEY] = submitted
        self._pending_prefix[request_id] = prefix
        return DuplexAppendPlan(prompt=prompt)

    def runtime_patch_for_submitted_prompt(self, prompt: dict[str, object]) -> Mapping[str, object] | None:
        submitted = prompt.pop(_SYSTEM2_SUBMITTED_KEY, None)
        return None if submitted is None else {_SYSTEM2_SUBMITTED_KEY: submitted}

    def reconcile_submitted_runtime(
        self, current: Mapping[str, object], updated: Mapping[str, object]
    ) -> dict[str, object] | None:
        """Consume only the matching result or reset after Stage 0 accepts it."""
        submitted = cast(tuple[str, int | None] | None, updated.get(_SYSTEM2_SUBMITTED_KEY))
        if submitted is None:
            return None
        call_id, index = submitted
        reconciled = dict(current)
        system2 = _system2(current)
        if system2 is None or system2["call_id"] != call_id:
            return reconciled
        if index is None:
            reconciled.pop(_SYSTEM2_KEY)
        elif system2["results"] and system2["results"][0]["index"] == index:
            head, *remaining = system2["results"]
            if head["final"]:
                reconciled.pop(_SYSTEM2_KEY)
            else:
                reconciled[_SYSTEM2_KEY] = {**system2, "results": remaining}
        return reconciled

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        call = model_result.get(FUNCTION_CALL_KEY)
        return dict(call) if isinstance(call, Mapping) else None

    def note_published_function_call(
        self, runtime_config: Mapping[str, object], *, call_id: str, history_len: int
    ) -> dict[str, object]:
        system2: _System2 = {
            "call_id": call_id,
            "next_index": 0,
            "results": [],
            "reset": False,
            "launch_window": int(call_id.rsplit("_", 1)[1]),
        }
        return {**runtime_config, _SYSTEM2_KEY: system2}

    def queued_tool_call_id(self, runtime_config: Mapping[str, object]) -> str | None:
        system2 = _system2(runtime_config)
        return system2["call_id"] if system2 is not None and not system2["reset"] else None

    def model_tool_cancellation(
        self, runtime_config: Mapping[str, object], model_result: Mapping[str, object]
    ) -> str | None:
        if model_result.get(FUNCTION_CANCEL_KEY) is True:
            system2 = _system2(runtime_config)
            return system2["call_id"] if system2 is not None else None
        return None

    def prepare_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        item: Mapping[str, object],
        *,
        history_len: int,
    ) -> DuplexFunctionOutput:
        system2 = _system2(current)
        if (
            item.get("name") != SYSTEM2_LAUNCH
            or system2 is None
            or system2["reset"]
            or item.get("call_id") != system2["call_id"]
        ):
            raise DuplexRuntimeConfigError(
                "no active System 2 call for this result", code="invalid_function_call_output"
            )
        raw = item.get("output")
        output = None
        if isinstance(raw, str):
            try:
                output = json.loads(raw)
            except (ValueError, RecursionError):
                pass
        if (
            not isinstance(output, dict)
            or type(index := output.get("result_index")) is not int
            or index < 0
            or not isinstance(content := output.get("content"), str)
            or not isinstance(final := output.get("final"), bool)
        ):
            raise DuplexRuntimeConfigError(
                'a System 2 result must be {"result_index": non-negative int, "content": str, "final": bool}',
                code="invalid_function_call_output",
            )
        if index < system2["next_index"]:
            # The index is an idempotency key; the first accepted body wins.
            return DuplexFunctionOutput(settle=False, continue_response=False)
        if index != system2["next_index"]:
            raise DuplexRuntimeConfigError(
                f"expected System 2 result_index {system2['next_index']}, got {index}",
                code="invalid_function_call_output",
            )
        if len(content) > _MAX_RESULT_CHARS:
            raise DuplexRuntimeConfigError("System 2 result is too long", code="invalid_function_call_output")
        results = system2["results"]
        token_ids = self._encode_tool_block(content)
        if len(token_ids) > _MAX_QUEUED_TOOL_TOKENS:
            raise DuplexRuntimeConfigError(
                "one System 2 result exceeds the ToolBlock token limit", code="invalid_function_call_output"
            )
        if (
            len(results) >= _MAX_QUEUED_RESULTS
            or len(token_ids) + sum(len(result["token_ids"]) for result in results) > _MAX_QUEUED_TOOL_TOKENS
        ):
            raise DuplexRuntimeConfigError("System 2 result queue is full", code="function_response_backlog")
        segment: _System2Result = {"index": index, "token_ids": token_ids, "final": final}
        updated: _System2 = {**system2, "next_index": index + 1, "results": [*results, segment]}
        # Do not create a synthetic input window or request a response.
        return DuplexFunctionOutput({**current, _SYSTEM2_KEY: updated}, settle=final, continue_response=False)

    def runtime_config_for_abandoned_tool_call(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        abandonment: ToolCallAbandonment,
        *,
        history_len: int,
    ) -> dict[str, object] | None:
        system2 = _system2(current)
        if system2 is None or system2["call_id"] != abandonment.origin.call_id:
            return None
        if abandonment.reason is ToolCallAbandonReason.MODEL_CANCELLED:
            # The worker already saw its own cancel action.
            return {key: value for key, value in current.items() if key != _SYSTEM2_KEY}
        return {**current, _SYSTEM2_KEY: {**system2, "results": [], "reset": True}}

    def retire_pending_function_output(
        self, config: DuplexSessionConfig, current: Mapping[str, object]
    ) -> dict[str, object] | None:
        if _SYSTEM2_KEY in current:
            return {key: value for key, value in current.items() if key != _SYSTEM2_KEY}
        return None

    def _encode_tool_block(self, content: str) -> list[int]:
        tokenizer = self._tokenizer(self._instructions_model_config)
        if tokenizer is None:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 cannot encode a System 2 result")
        text = TOOL_BLOCK_TEMPLATE.format(content=content)
        token_ids = [int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False)]  # type: ignore[attr-defined]
        special = {int(token_id) for token_id in tokenizer.added_tokens_decoder}  # type: ignore[attr-defined]
        special.update(int(token_id) for token_id in tokenizer.all_special_ids)  # type: ignore[attr-defined]
        # Only the wrapper may be special: a special token in the content would
        # read as protocol, and a stray <|im_end|> would end the block early.
        if (
            token_ids[:1] != [TOOL_BLOCK_START]
            or token_ids[-2:] != [TOOL_BLOCK_END, TOOL_BLOCK_NEWLINE]
            or any(token_id in special for token_id in token_ids[1:-2])
        ):
            raise DuplexRuntimeConfigError(
                "a System 2 result's content must not contain special tokens", code="invalid_function_call_output"
            )
        return token_ids

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        del segment_token_ids, segment_output_metadata, streaming_context
        if not segment_finished:
            return None
        # A stage past Stage 0 has nothing to decide: its output is audio, and the
        # orchestrator forwards it on its own.
        if stage_id > 0:
            return None
        # The segment snapshot holds only the step that closed the window, so
        # the decision comes from the output's own cumulative token history.
        decision = window_decision(window_token_ids(output))
        if decision is None:
            return None
        native_decision = "listen" if decision == "listen" else "speak"
        request_id = getattr(output, "request_id", "")
        session_key = self._request_session_keys.get(request_id, request_id)
        locked = self._speak_turn_modalities.get(session_key)
        # The first window of a speak turn freezes the modalities the Talker
        # will see. A text-only turn never starts the Talker; a later window of
        # an audio turn cannot be dropped without leaving the Talker mid-turn.
        if decision != "listen" and locked is None:
            bound = getattr(self, "output_modalities", None)
            if bound is not None:
                locked = self._speak_turn_modalities[session_key] = _modalities(bound)
        wants_audio = locked is None or "audio" in locked
        if decision == "turn_end":
            self._speak_turn_modalities.pop(session_key, None)
        # A speak window still has its audio to produce, so it goes to the next
        # stage. A listen window is finished here, and so is a speak window when
        # Stage 0 is the last stage or the turn was opened without audio.
        if stage_id < final_stage_id and decision != "listen" and wants_audio:
            return None
        return DuplexOutputDecision(
            action=DuplexOutputAction.DIRECT_RESPONSE,
            metadata={
                "duplex_direct_response": True,
                "duplex_native_decision": native_decision,
                "model_listen": native_decision == "listen",
            },
        )

    def commit_append_plan(self, request_id: str) -> None:
        prefix = self._pending_prefix.pop(request_id, None)
        if prefix is not None:
            self._submitted_prefix[request_id] = prefix
        audio_state = self._pending_system_audio.pop(request_id, None)
        if audio_state is not None:
            audio_state.system_audio_features = ()

    def _close_session(self, session_id: str) -> None:
        from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session

        for request_id in list(self._request_session_keys):
            if duplex_resource_request_belongs_to_session(request_id, session_id):
                key = self._request_session_keys.pop(request_id)
                self._speak_turn_modalities.pop(key, None)
                self._pending_prefix.pop(request_id, None)
                self._submitted_prefix.pop(request_id, None)
                audio_state = self._pending_system_audio.pop(request_id, None)
                if audio_state is not None:
                    audio_state.system_audio_features = ()

    def create_session_state(self) -> Qwen3OmniDuplexSessionState:
        return Qwen3OmniDuplexSessionState()

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        supports_multi_session = max_sessions > 1
        return DuplexCapabilities(
            supports_model_native_turn_policy=True,
            supports_external_turn_signal=False,
            supports_client_commit=False,
            supports_barge_in=False,
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=False,
            supports_turn_commit_only=False,
            supports_model_internal_state=True,
            supports_stage_resumption=True,
            supports_core_resumable_request=True,
            supports_stage_connector_handoff=False,
            required_input_modalities=frozenset({"audio"}),
            optional_input_modalities=frozenset(),
            supports_independent_io_streams=False,
            supports_realtime_endpoint=True,
            supports_multi_session=supports_multi_session,
            supports_multi_session_same_replica=supports_multi_session,
            supports_session_lease=True,
            supports_session_resume=True,
            session_admission_mode="engine_managed",
            supports_audio_truncate=False,
            requires_model_runner_kv=True,
            requires_native_stage_role=True,
            adapter_patterns=["scheduler_data_plane"],
            signal_sources=["model_native"],
            stage_handoff_transport="scheduler_data_plane",
            chunk_period_ms=UNIT_DURATION_MS,
            target_barge_in_latency_ms=None,
            tool_mode="system2_control",
            function_call_output_continuation="automatic",
        )

    def _load_supported_speakers(self, model_config: object | None) -> None:
        if self._supported_speakers is not None or model_config is None:
            return
        try:
            # Stage 0's config is the full Omni config; the voice rows are the
            # Talker's ``talker_config.speaker_id`` mapping.
            self._supported_speakers = get_supported_speakers_from_hf_config(model_config.hf_config)
        except Exception:
            logger.warning("Qwen3-Omni-Duplex could not read the checkpoint's voice list", exc_info=True)
            self._supported_speakers = set()

    def _resolve_voice(self, requested: object, *, system_audio_count: int) -> str | None:
        """The voice a session speaks with, or ``None`` for the checkpoint's default.

        Three cases, and nothing else:

        * no name -- ``None``, so every turn opens on the checkpoint's default;
        * a name other than ``clone`` -- resolved against
          ``talker_config.speaker_id``, and refused rather than left to the
          Talker, which would draw the default voice instead;
        * ``clone`` -- row 2300, the frozen zero row whose timbre comes from a
          Voice Reference, taken only when the system prompt carries audio and
          refused when it carries none.

        The reference's ``resolve_speaker_id`` treats ``clone`` as a protocol
        constant resolved before the config registers it, so the row is read
        from the protocol and not from ``talker_config``; a disagreement, if the
        config ever declares one with another value, is a mismatch the caller
        can see in the served row.
        """
        if not isinstance(requested, str) or not requested.strip():
            return None
        name = requested.lower().strip()
        supported = self._supported_speakers or set()
        if not supported:
            # The reference requires a non-empty ``talker_config.speaker_id``
            # mapping before it resolves any name, ``clone`` included.
            raise DuplexRuntimeConfigError(
                f"Cannot select voice {requested!r}: the stage-0 model config declares no talker_config.speaker_id",
                code="invalid_speaker",
            )
        if name == CLONE_SPEAKER_NAME:
            if system_audio_count < 1:
                raise DuplexRuntimeConfigError(
                    f"Qwen3-Omni-Duplex voice {CLONE_SPEAKER_NAME!r} requires a Voice Reference audio "
                    "in the system prompt, but the system prompt has none",
                    code="invalid_speaker",
                )
            return CLONE_SPEAKER_NAME
        try:
            return validate_requested_speaker(name, supported)
        except ValueError as exc:
            raise DuplexRuntimeConfigError(str(exc), code="invalid_speaker") from exc

    async def prepare_session(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> tuple[dict[str, object], Qwen3OmniDuplexSessionState]:
        if SYSTEM_ITEMS_KEY not in config.extra_body:
            runtime = await self.prepare_runtime_config(config, model_config=model_config)
            return runtime, self.create_session_state()
        self.validate_client_extra_body(config.extra_body)
        if config.ref_audio:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 does not take reference audio")
        if config.instructions:
            raise DuplexRuntimeConfigError(
                "system_items cannot be combined with instructions", code="invalid_system_items"
            )
        self._instructions_model_config = model_config
        self._load_supported_speakers(model_config)
        runtime, prefix = await self._prepare_system_items(config, model_config=model_config)
        state = self.create_session_state()
        state.system_audio_features = prefix.audio
        return {**runtime, "model_type": PLUGIN_ID, "duplex_session_key": uuid4().hex}, state

    async def _prepare_system_items(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> tuple[dict[str, object], SystemPrefix]:
        items = await load_system_items(config.extra_body[SYSTEM_ITEMS_KEY], model_config=model_config)
        prefix = await asyncio.to_thread(self._encode_system_items, model_config, items)
        voice = self._resolve_voice(config.voice, system_audio_count=len(prefix.audio))
        config.instructions = None
        config.extra_body.pop(SYSTEM_ITEMS_KEY)
        return {
            "instructions": None,
            "voice": voice,
            "system_prefix_token_ids": list(prefix.token_ids),
            SYSTEM_AUDIO_SPANS_KEY: [[item.start, item.stop] for item in prefix.audio],
        }, prefix

    def _encode_system_items(self, model_config: ModelConfig | None, items: list[SystemItem]) -> SystemPrefix:
        from vllm.transformers_utils.processor import cached_processor_from_config

        tokenizer = self._tokenizer(model_config)
        if tokenizer is None or model_config is None:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 cannot encode the system prompt")
        # 预留首窗、下一窗的闭合符及两窗各自的采样空间。
        reserve = 2 * (AUDIO_WINDOW_PROMPT_TOKENS + MAX_GENERATED_TOKENS_PER_WINDOW) + 1
        thinker = model_config.hf_config.thinker_config
        audio_tokens = (thinker.audio_start_token_id, thinker.audio_token_id, thinker.audio_end_token_id)

        def extract(waveform: NDArray[np.float32], rate: int) -> tuple[torch.Tensor, int]:
            extractor = cached_processor_from_config(model_config).feature_extractor
            return extract_audio_features(extractor, waveform, rate)

        return build_system_prefix(
            items,
            encode_text=lambda text: tokenizer.encode(text, add_special_tokens=False),
            special_ids=tokenizer.all_special_ids,
            extract_features=extract,
            audio_tokens=audio_tokens,
            max_tokens=model_config.max_model_len - reserve,
        )

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: object | None
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        if config.ref_audio:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 does not take reference audio")
        self._load_supported_speakers(model_config)
        voice = self._resolve_voice(config.voice, system_audio_count=0)
        # Record the sentence actually encoded. Later updates compare against
        # this, not against a missing field.
        self._instructions_model_config = model_config
        effective = _effective_instructions(config.instructions)
        config.instructions = effective
        prefix = self._encode_system_prefix(model_config, effective)
        if prefix is None:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 cannot encode the system prompt")
        return {
            "model_type": PLUGIN_ID,
            "instructions": effective,
            "voice": voice,
            "system_prefix_token_ids": list(prefix),
            "duplex_session_key": uuid4().hex,
        }

    async def prepare_session_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        *,
        previous: DuplexSessionConfig,
        payload: Mapping[str, object],
        state: DuplexModelSessionState,
    ) -> tuple[dict[str, object], Callable[[], None] | None]:
        del previous
        assert isinstance(state, Qwen3OmniDuplexSessionState)
        has_items = SYSTEM_ITEMS_KEY in config.extra_body
        has_instructions = "instructions" in payload
        if state.context_locked and (has_items or has_instructions):
            raise DuplexRuntimeConfigError(
                "session.update cannot include instructions or system_items after the first window is accepted",
                code="instructions_update_unsupported",
            )
        if has_items:
            if payload.get("instructions"):
                raise DuplexRuntimeConfigError(
                    "system_items cannot be combined with instructions", code="invalid_system_items"
                )
            patch, prefix = await self._prepare_system_items(config, model_config=self._instructions_model_config)
            runtime = self.runtime_config_for_update(config, {**current, **patch})

            def install_audio() -> None:
                state.system_audio_features = prefix.audio

            return runtime, install_audio
        if SYSTEM_AUDIO_SPANS_KEY in current and has_instructions and config.instructions:
            runtime = dict(current)
            runtime.pop(SYSTEM_AUDIO_SPANS_KEY)
            requested = _effective_instructions(config.instructions)
            prefix_ids = self._encode_system_prefix(self._instructions_model_config, requested)
            if prefix_ids is None:
                raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 cannot encode the system prompt")
            runtime.update(instructions=requested, system_prefix_token_ids=list(prefix_ids))
            runtime = self.runtime_config_for_update(config, runtime)

            def clear_audio() -> None:
                state.system_audio_features = ()

            return runtime, clear_audio
        return self.runtime_config_for_update(config, current), None

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        updated = dict(current)
        # The candidate carries the voice in use unless the update named another
        # one or cleared it, so resolving it here keeps the next turn honest.
        if SYSTEM_ITEMS_KEY in config.extra_body:
            raise DuplexRuntimeConfigError(
                "system_items is only accepted when opening a session", code="invalid_system_items"
            )
        spans = current.get(SYSTEM_AUDIO_SPANS_KEY)
        updated["voice"] = self._resolve_voice(
            config.voice, system_audio_count=len(spans) if isinstance(spans, list) else 0
        )
        requested = _effective_instructions(config.instructions)
        current_effective = _effective_instructions(updated.get("instructions"))
        if SYSTEM_AUDIO_SPANS_KEY in current:
            if config.instructions:
                raise DuplexRuntimeConfigError(
                    "instructions cannot replace system_items", code="instructions_update_unsupported"
                )
            config.instructions = None
        elif requested != current_effective:
            session_key = current.get("duplex_session_key")
            if any(self._request_session_keys.get(request_id) == session_key for request_id in self._submitted_prefix):
                raise DuplexRuntimeConfigError(
                    "session.update cannot change the system prompt after the first window is accepted",
                    code="instructions_update_unsupported",
                )
            prefix = self._encode_system_prefix(self._instructions_model_config, requested)
            if prefix is None:
                raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 cannot encode the system prompt")
            config.instructions = requested
            updated["instructions"] = requested
            updated["system_prefix_token_ids"] = list(prefix)
        else:
            config.instructions = current_effective
            if updated.get("instructions") != current_effective:
                updated["instructions"] = current_effective
        # A speak turn already snapshotted its modalities. Drop a different set
        # and keep the other fields. The same set in another order is not a change.
        locked = self._speak_turn_modalities.get(str(current.get("duplex_session_key", "")))
        if locked is not None and _modality_set(config.modalities) != _modality_set(locked):
            config.modalities = list(locked)
        return updated

    def _tokenizer(self, model_config: object | None) -> PreTrainedTokenizerBase | None:
        model_path = getattr(model_config, "model", None)
        if not isinstance(model_path, str) or not model_path:
            return None
        if model_path not in self._tokenizers:
            from transformers import AutoTokenizer

            try:
                self._tokenizers[model_path] = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=True, local_files_only=True
                )
            except (OSError, ValueError):
                return None
        return self._tokenizers[model_path]

    def _encode_system_prefix(self, model_config: object | None, instructions: str) -> tuple[int, ...] | None:
        tokenizer = self._tokenizer(model_config)
        if tokenizer is None:
            return None
        try:
            token_ids = tokenizer.encode(  # type: ignore[attr-defined]
                SYSTEM_PREFIX_TEMPLATE.format(instructions=instructions), add_special_tokens=False
            )
        except ValueError:
            return None
        if not token_ids:
            return None
        return tuple(int(token_id) for token_id in token_ids)

    def _system_prefix_token_ids(self, runtime_config: Mapping[str, object]) -> tuple[int, ...]:
        raw = runtime_config.get("system_prefix_token_ids")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 has no encoded system prompt")
        try:
            return tuple(int(token_id) for token_id in raw)
        except (TypeError, ValueError) as exc:
            raise DuplexRuntimeConfigError("Qwen3-Omni-Duplex Stage 0 system prompt is not encoded") from exc
