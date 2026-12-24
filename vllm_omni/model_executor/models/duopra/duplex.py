# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict, cast

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.common.duplex.payload import payload_audio
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import TOKENIZER_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import (
    APPEND_OBSERVATION_TOKEN_IDS_KEY,
    INTERRUPTION_KEY,
)
from vllm_omni.model_executor.models.realtime_venus.duplex import RealtimeVenusDuplexPlugin

if TYPE_CHECKING:
    from vllm.config import ModelConfig

_TOOLS = "duopra_tools"
_SCHEMA = "duopra_schema_snapshot"
_SUBMITTED = "duopra_schema_submitted"
_MAX_TOOLS = 8
_MAX_SCHEMA_BYTES = 24 * 1024
_MAX_SCHEMA_TOKENS = 4096


class _SchemaSnapshot(TypedDict):
    generation: int
    body: str
    token_ids: list[int]


def _schema_error(message: str) -> DuplexRuntimeConfigError:
    return DuplexRuntimeConfigError(message, code="invalid_duopra_tools")


def _schema_body(tools: object) -> str:
    if not isinstance(tools, list) or len(tools) > _MAX_TOOLS:
        raise _schema_error("duopra_tools must be a list of at most eight tool schemas")
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, dict):
            raise _schema_error("each Duopra tool must be an object")
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise _schema_error("Duopra tool names must be nonempty and unique")
        if not isinstance(tool.get("description"), str) or not isinstance(tool.get("parameters"), dict):
            raise _schema_error("each Duopra tool needs a description and a parameters object")
        if "returns" in tool and not isinstance(tool["returns"], dict):
            raise _schema_error("Duopra tool returns must be an object when present")
        names.add(name)

    observation = {
        "tools": tools,
        "private_action_protocol": {
            "call_required_fields": ["op", "call_id", "tool", "arguments"],
            "call_op": "call",
            "arguments_type": "object",
            "schema_version": "optional metadata",
            "rule": (
                "This tools list replaces the previous list. Use one complete JSON object per delegate. "
                "Close each delegate before opening another. Every business tool uses op=call. "
                "Use visible names and required parameter keys. Do not split headers from arguments."
            ),
        },
    }
    try:
        body = json.dumps(observation, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        body = body.replace("<", "\\u003c").replace(">", "\\u003e")
        size = len(body.encode())
    except (TypeError, ValueError, RecursionError) as exc:
        raise _schema_error("duopra_tools must contain valid JSON") from exc
    if size > _MAX_SCHEMA_BYTES:
        raise _schema_error("duopra_tools exceeds the 24 KiB observation limit")
    return body


class DuopraDuplexPlugin(RealtimeVenusDuplexPlugin):
    plugin_id = "duopra"
    private_runtime_config_keys = RealtimeVenusDuplexPlugin.private_runtime_config_keys | {_SCHEMA, _SUBMITTED}

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return replace(super().capabilities(max_sessions=max_sessions), tool_mode="delegate_action")

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        runtime = await super().prepare_runtime_config(config, model_config=model_config)
        return self._configure_schema(config, runtime)

    def runtime_config_for_update(
        self, config: DuplexSessionConfig, current: Mapping[str, object]
    ) -> dict[str, object]:
        return self._configure_schema(config, super().runtime_config_for_update(config, current))

    def _configure_schema(self, config: DuplexSessionConfig, runtime: dict[str, object]) -> dict[str, object]:
        if _TOOLS not in config.extra_body:
            return runtime
        body = _schema_body(config.extra_body[_TOOLS])
        previous = cast(_SchemaSnapshot | None, runtime.get(_SCHEMA))
        if previous is not None and previous["body"] == body:
            return runtime
        tokenizer = self._tokenizers.get(str(runtime.get(TOKENIZER_KEY, "")))
        if tokenizer is None:
            raise _schema_error("Duopra tokenizer is unavailable")
        ids = [
            *tokenizer.encode("<backend>", add_special_tokens=False),
            *tokenizer.encode(body, add_special_tokens=False, split_special_tokens=True),
            *tokenizer.encode("</backend>", add_special_tokens=False),
        ]
        if len(ids) > _MAX_SCHEMA_TOKENS:
            raise _schema_error("duopra_tools exceeds the 4096-token observation limit")
        generation = 1 if previous is None else previous["generation"] + 1
        runtime[_SCHEMA] = _SchemaSnapshot(generation=generation, body=body, token_ids=ids)
        return runtime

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
        schema = cast(_SchemaSnapshot | None, runtime_config.get(_SCHEMA))
        submitted = runtime_config.get(_SUBMITTED)
        runtime_config = {k: v for k, v in runtime_config.items() if k not in (_SCHEMA, _SUBMITTED)}
        stamp = None
        if (
            schema is not None
            and isinstance(payload, Mapping)
            and payload.get(INTERRUPTION_KEY) is not True
            and (payload_audio(payload) is not None or payload.get("video_frames"))
        ):
            candidate = (request_id, schema["generation"])
            if candidate != submitted:
                runtime_config[APPEND_OBSERVATION_TOKEN_IDS_KEY] = schema["token_ids"]
                stamp = candidate
        plan = super().plan_append(
            request_id=request_id,
            fence=fence,
            session_config=session_config,
            runtime_config=runtime_config,
            seq=seq,
            turn_seq=turn_seq,
            payload=payload,
            final=final,
            sampling_params=sampling_params,
        )
        if stamp is not None:
            plan.prompt[_SUBMITTED] = stamp
        return plan

    def runtime_patch_for_submitted_prompt(self, prompt: dict[str, object]) -> Mapping[str, object] | None:
        result_patch = super().runtime_patch_for_submitted_prompt(prompt)
        stamp = prompt.pop(_SUBMITTED, None)
        if stamp is None:
            return result_patch
        return {**(result_patch or {}), _SUBMITTED: stamp}

    def reconcile_submitted_runtime(
        self, current: Mapping[str, object], updated: Mapping[str, object]
    ) -> Mapping[str, object]:
        # A schema-only submission must not consume pending Venus tool results.
        result_patch = super().runtime_patch_for_submitted_prompt(dict(updated))
        result_state = super().reconcile_submitted_runtime(current, updated) if result_patch else current
        if _SUBMITTED not in updated:
            return result_state
        return {**result_state, _SUBMITTED: updated[_SUBMITTED]}
