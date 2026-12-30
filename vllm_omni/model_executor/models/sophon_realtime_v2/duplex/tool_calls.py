# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tool-call parsing and prompt helpers for Sophon-Realtime v2.

The DuplexJev Thinker emits tool calls in the same XML envelope the cowork
chat template uses for chat-completions tool calls:

    <tool_call>
    <function=name>
    <parameter=key>
    value
    </parameter>
    </function>
    </tool_call>

``parse_calls`` extracts one or more of those blocks from raw model text.
``call_xml`` serialises a call back into that format for history messages.
``GUIDE`` is appended to the system prompt when tools are declared so the
model knows when and how to call them (verbatim from the official gateway).
"""

from __future__ import annotations

import json
import re

# Maximum number of tool-call rounds per user turn (matches official default).
TOOL_ROUNDS: int = 6

# Per-language thinker addendum for tool mode (gateway.py:363-367 verbatim).
# Tells the model the spoken lead-in is handled by the voice module so it should
# decide quickly and call the tool with the user's own words.
TGUIDE: dict[str, str] = {
    "zh": (
        '\n\n【本次运行方式】开场的那句过渡语（“好嘞”“我查一下”之类）由语音模块替你说，你不用写、也不用考虑要不要先说。你只需判断：用户要的事需要后端或设备（查实时信息、控制设备、调用功能）就立刻调用工具，参数用用户原话；闲聊、常识直接回答。不要反复斟酌规则。'
    ),
    "en": (
        '\n\n[How this runs] The short spoken lead-in ("Sure", "Let me check") is said for you by the voice module; do not write it or weigh whether to say it first. Only decide: if the request needs the backend or a device (live information, device control, a function), call the tool right away with the user\'s own words; answer chit-chat and general knowledge yourself. Do not deliberate over the rules.'
    ),
}

# Seconds to wait for a function_call_output before continuing with an error text.
TOOL_WAIT: float = 30.0

# Budget suffix used when the thinker exceeds its reasoning budget.
TOOL_BUDGET: int = 1200

# Filler line spoken while the tool is running (by language).
TOOL_FILLER: dict[str, str] = {
    "en": "Let me check.",
    "zh": "我查一下。",
}

# System-prompt addendum injected when tools are declared.
# Source: adventists-ai/Sophon-Realtime-v2-29B/gateway.py:200–207 (verbatim).
GUIDE: str = (
    "\n\nTool use: as soon as the request is clear, call the tool. "
    "Fill arguments with the user's own words (e.g. 'my house', 'the office', 'P52'); "
    "do not ask for details the tool does not require. "
    "If the user changes their mind, follow the latest instruction. "
    "Call one tool at a time; after each result, go on with the next step "
    "the user asked for until all steps are done. Never invent results. "
    "Write IDs and codes the way they are written, not spoken: "
    "'X dash R seven seven' -> XR77, 'Q dash four' -> Q4, "
    "'M N P four five six' -> MNP456. "
    "For arguments with a fixed set of values, use exactly one of the "
    "values in the tool definition."
)

_TC_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_PA_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def parse_calls(text: str) -> list[dict[str, object]]:
    """Extract tool calls from raw Thinker output.

    Returns a list of ``{"name": str, "arguments": dict}`` dicts.
    """
    out: list[dict[str, object]] = []
    for block in _TC_RE.findall(text or ""):
        m = _FN_RE.search(block)
        if m:
            args: dict[str, object] = {}
            for key, value in _PA_RE.findall(m.group(2)):
                value = value.strip()
                try:
                    args[key] = json.loads(value)
                except Exception:
                    args[key] = value
            out.append({"name": m.group(1).strip(), "arguments": args})
            continue
        try:
            parsed = json.loads(block.strip())
            out.append({"name": parsed["name"], "arguments": parsed.get("arguments") or {}})
        except Exception:
            pass
    return out


def call_xml(name: str, arguments: dict[str, object] | str) -> str:
    """Serialise one call back into the template XML for history messages."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except Exception:
            arguments = {}
    params = "".join(
        "<parameter={key}>\n{val}\n</parameter>\n".format(
            key=k,
            val=v if isinstance(v, str) else json.dumps(v, ensure_ascii=False),
        )
        for k, v in (arguments or {}).items()
    )
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def tool_result_note(name: str, arguments: dict[str, object] | str, output: str) -> str:
    """One-line record of a completed call, prepended to the thought.

    Mirrors the official gateway's ``[called name(args) -> out]`` summary so
    the Speaker writes its answer from the result text.
    """
    if isinstance(arguments, str):
        args_text = arguments
    else:
        args_text = json.dumps(arguments, ensure_ascii=False)
    return f"[called {name}({args_text}) -> {str(output)[:600]}]"
