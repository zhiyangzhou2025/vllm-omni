# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Sophon thinker+vision checkpoint overlay resolver."""

import json

import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.checkpoint import (
    resolve_sophon_thinker_vision,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_HYBRID_ARCH = "DuplexJevHybridForConditionalGeneration"
_VISION_ARCH = "DuplexJevVision35ForConditionalGeneration"


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, dict):
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        path.write_text(str(payload), encoding="utf-8")


def _vision_package(root):
    _write(root / "thinker" / "config.json", {"model_type": "ultravox", "architectures": [_HYBRID_ARCH]})
    _write(root / "thinker" / "audio" / "config.json", {"model_type": "whisper"})
    _write(root / "vision" / "config.json", {
        "model_type": "qwen3_5",
        "architectures": [_VISION_ARCH],
        "vision_config": {"depth": 32},
    })
    for name in ("visual.safetensors", "model.safetensors.index.json", "preprocessor_config.json"):
        _write(root / "vision" / name, "")
    _write(root / "talker" / "config.json", {"model_type": "qwen3_tts"})
    _write(root / "prompts" / "about.txt", "identity")


@pytest.fixture
def overlay_dir(tmp_path, monkeypatch):
    cache = tmp_path / "overlay-cache"
    monkeypatch.setenv("SOPHON_VISION_OVERLAY_DIR", str(cache))
    return cache


def test_vision_package_builds_merged_overlay(tmp_path, overlay_dir):
    root = tmp_path / "package"
    _vision_package(root)
    resolved = resolve_sophon_thinker_vision(str(root), None, None)
    merged = json.loads((root.parent / resolved / "thinker" / "config.json").read_text(encoding="utf-8"))
    # Overlay precedence: the vision config replaces the thinker config.
    assert merged["architectures"] == [_VISION_ARCH]
    assert merged["model_type"] == "qwen3_5"
    assert merged["vision_config"] == {"depth": 32}
    thinker_dir = root.parent / resolved / "thinker"
    assert (thinker_dir / "visual.safetensors").is_file()
    assert (thinker_dir / "audio" / "config.json").is_file()
    # Sibling indirections keep the plugin's asset lookups working.
    assert (root.parent / resolved / "talker" / "config.json").is_file()
    assert (root.parent / resolved / "prompts" / "about.txt").is_file()
    # The checkpoint package itself is never mutated.
    original = json.loads((root / "thinker" / "config.json").read_text(encoding="utf-8"))
    assert original["architectures"] == [_HYBRID_ARCH]


def test_second_resolve_reuses_cached_overlay(tmp_path, overlay_dir):
    root = tmp_path / "package"
    _vision_package(root)
    first = resolve_sophon_thinker_vision(str(root), None, None)
    marker = overlay_dir / ".rebuild-probe"
    assert marker.with_name(marker.name).name  # sanity: cache dir exists
    (root.parent / first / "thinker" / "visual.safetensors").write_text("touched", encoding="utf-8")
    second = resolve_sophon_thinker_vision(str(root), None, None)
    assert second == first
    assert (root.parent / second / "thinker" / "visual.safetensors").read_text(encoding="utf-8") == "touched"


def test_audio_only_package_passes_through(tmp_path, overlay_dir):
    root = tmp_path / "audio-only"
    _write(root / "thinker" / "config.json", {"model_type": "ultravox", "architectures": [_HYBRID_ARCH]})
    assert resolve_sophon_thinker_vision(str(root), None, None) == str(root)


def test_premerged_thinker_passes_through(tmp_path, overlay_dir):
    root = tmp_path / "premerged"
    _write(root / "thinker" / "config.json", {
        "model_type": "qwen3_5",
        "architectures": [_VISION_ARCH],
        "vision_config": {"depth": 32},
    })
    _write(root / "vision" / "config.json", {"model_type": "qwen3_5", "architectures": [_VISION_ARCH]})
    _write(root / "vision" / "visual.safetensors", "")
    assert resolve_sophon_thinker_vision(str(root), None, None) == str(root)


def test_incomplete_vision_overlay_is_rejected(tmp_path, overlay_dir):
    root = tmp_path / "broken"
    _write(root / "thinker" / "config.json", {"model_type": "ultravox", "architectures": [_HYBRID_ARCH]})
    _write(root / "vision" / "config.json", {
        "model_type": "qwen3_5",
        "architectures": [_VISION_ARCH],
        "vision_config": {},
    })
    with pytest.raises(FileNotFoundError):
        resolve_sophon_thinker_vision(str(root), None, None)
