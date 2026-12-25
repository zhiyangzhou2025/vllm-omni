# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon v2 default whole-clause guards while reasoning is in progress."""

import regex

FILLERS = {"en": (" Let me", " Hold on, let me"), "zh": (" 让我", " 等一下，我")}
HOLD_SECONDS = 3.0
END_SECONDS = 8.0
QUIET_SECONDS = 0.8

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


def guarded(text: str) -> bool:
    return bool(_CONCLUSION.search(text) or _NUMBER.search(text) or _VERDICT.search(text))


def estimated_seconds(text: str) -> float:
    return sum(0.22 if ord(char) > 0x2E80 else 0.065 for char in text)
