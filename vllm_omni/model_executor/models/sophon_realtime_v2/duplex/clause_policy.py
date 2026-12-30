# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon v2 default whole-clause guards while reasoning is in progress."""

import regex

FILLERS = {"en": (" Let me", " Hold on, let me"), "zh": (" 让我", " 等一下，我")}
HOLD_SECONDS = 3.0
END_SECONDS = 8.0
QUIET_SECONDS = 0.8
# Maximum seconds to silently wait for Thinker's tool decision after the first
# clause (gateway.py TWAIT).  Matches official default TWAIT=90.
TWAIT_SECONDS = 90.0
# Resume speaking when playback remaining falls below this threshold
# (gateway.py: buf_end - now < LEAD - TQUIET  =>  1.2 - 0.3 = 0.9).
TWAIT_RESUME_SECONDS = 0.9

_CONCLUSION = regex.compile(r"answer is|答案是", regex.I)
_NUMBER = regex.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|[一二三四五六七八九十两]个",
    regex.I,
)
_VERDICT = regex.compile(
    r"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W"
    r"|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b"
    r"|\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立",
    regex.I,
)
# Tool-session guards (gateway.py:388 TOOLNEG + tool_mark patterns).
# Applied only when tools are declared so they don't block non-tool sessions.
_TOOLNEG = regex.compile(
    r"(已经?|都)(帮你|帮您|为您|给你|给您|为你)?(关|开|打开|关闭|关掉|调|设置|设好|切换|播放|发送|发出|完成|办好|搞定|订好|预约)"
    r"|(关|开|调|设置|办|弄|搞)好了|搞定了"
    r"|\b(done|turned (on|off)|switched (on|off)|all set)\b"
    r"|没有实时|无法(获取|查|联网|访问)|查不到|没法查|不能查|没有联网|不知道(现在|今天|明天)"
    # Catch wider "没法...查/看" and "无法...查/看" patterns with optional words between
    r"|没法\S{0,6}(查|看|获取|访问|联网)"
    r"|无法\S{0,6}(查|看|获取|访问|联网)"
    r"|(don.t|do not|cannot|can.t) (have|access|check|get|look)"
    r"|no (real.time|live) (data|information|access)|real-time (data|information|access)",
    regex.I,
)
# Fragments that mean the Speaker is writing a tool-call block into speech.
_TOOL_MARKUP = regex.compile(r"<\s*/?\s*(tool_call|function\b|function=|parameter)")
_TOOL_ARGS = regex.compile(r"^\s*\(\s*\w+\s*=")  # "(approve=True)" second half
_TOOL_CALLED = regex.compile(r"\[\s*called\b")


def guarded(text: str, *, tools: bool = False) -> bool:
    """Return True when this clause should be held or rewritten.

    ``tools=True`` also checks for unsupported-conclusion phrases and
    tool-call markup that the Speaker must not speak aloud.
    """
    if _CONCLUSION.search(text) or _NUMBER.search(text) or _VERDICT.search(text):
        return True
    if tools and (
        _TOOLNEG.search(text)
        or _TOOL_MARKUP.search(text)
        or _TOOL_ARGS.search(text)
        or _TOOL_CALLED.search(text)
    ):
        return True
    return False


def estimated_seconds(text: str) -> float:
    return sum(0.22 if ord(char) > 0x2E80 else 0.065 for char in text)
