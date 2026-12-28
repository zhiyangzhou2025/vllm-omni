# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Materialize the Sophon-Realtime v2 thinker+vision checkpoint overlay.

The Sophon-Realtime-v2-29B package ships an audio-only ``thinker/`` (DuplexJev
hybrid, ``DuplexJevHybridForConditionalGeneration``) and a ``vision/`` overlay
directory whose ``config.json`` declares ``vision_config`` and the
``DuplexJevVision35ForConditionalGeneration`` architecture.  The official
``serve.sh`` builds a merged directory by symlinking every ``thinker/`` file and
then covering it with the ``vision/`` files (config, image preprocessors,
``visual.safetensors``, the merged shard index, and the ``audio/`` tower config
the vision model reads instead of the top-level config).  This module reproduces
that file-level merge under the vLLM-Omni runtime cache so stage 0 can load the
vision-capable architecture without mutating the checkpoint package.

The resolver is a no-op for packages without ``vision/config.json``: stage 0
then keeps loading the audio-only thinker unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

_VISION_ARCH = "DuplexJevVision35ForConditionalGeneration"
_REQUIRED_VISION_FILES = (
    "config.json",
    "visual.safetensors",
    "model.safetensors.index.json",
    "preprocessor_config.json",
)


def _overlay_cache_dir() -> Path:
    env = os.environ.get("SOPHON_VISION_OVERLAY_DIR")
    if env:
        return Path(env)
    root = os.environ.get("VLLM_CACHE_ROOT")
    base = Path(root) if root else Path("/dev/shm")
    return base / "sophon_vision_overlay"


def _config_has_vision(config_path: Path) -> bool:
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and isinstance(cfg.get("vision_config"), dict)


def _config_declares_arch(config_path: Path, arch: str) -> bool:
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    archs = cfg.get("architectures")
    return isinstance(archs, list) and arch in archs


def _symlink_overlay(target_dir: Path, source_dir: Path) -> None:
    """Symlink every entry of ``source_dir`` into ``target_dir``, covering name clashes."""
    for entry in sorted(source_dir.iterdir()):
        dest = target_dir / entry.name
        if dest.is_symlink() or dest.exists():
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        dest.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())


def _build_overlay(root: Path, out_root: Path) -> Path:
    staging = out_root.parent / f".tmp-{out_root.name}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    merged = staging / "thinker"
    merged.mkdir(parents=True)
    try:
        _symlink_overlay(merged, root / "thinker")
        _symlink_overlay(merged, root / "vision")
        # Keep the plugin's thinker-relative asset lookups working: it reads
        # ``<parent>/talker`` and ``<parent>/prompts`` next to the stage-0 model.
        for sibling in ("talker", "prompts"):
            source = root / sibling
            if source.exists():
                link = staging / sibling
                if link.is_symlink() or link.exists():
                    if link.is_dir() and not link.is_symlink():
                        shutil.rmtree(link)
                    else:
                        link.unlink()
                link.symlink_to(source.resolve(), target_is_directory=True)
        if out_root.exists():
            shutil.rmtree(out_root)
        os.replace(staging, out_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return out_root


def resolve_sophon_thinker_vision(model: str, revision: str | None, task_type: str | None) -> str:
    """Resolve the pipeline root to a thinker+vision overlay when vision ships.

    Returns ``model`` unchanged when the package is audio-only or the thinker
    config already declares ``vision_config`` (pre-merged deployments).
    """
    del revision, task_type
    root = Path(model)
    if not root.is_dir():
        if "://" in model or not model:
            return model
        from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific  # noqa: PLC0415

        root = Path(
            download_weights_from_hf_specific(
                model_name_or_path=model,
                cache_dir=None,
                allow_patterns=["thinker/**", "vision/**", "talker/**", "prompts/**"],
                revision=revision,
                require_all=False,
            )
        )

    vision_dir = root / "vision"
    if not (vision_dir / "config.json").is_file():
        return model
    if _config_has_vision(root / "thinker" / "config.json"):
        return model
    for name in _REQUIRED_VISION_FILES:
        if not (vision_dir / name).is_file():
            raise FileNotFoundError(
                f"Sophon vision overlay is incomplete: {vision_dir / name} is missing"
            )
    vision_cfg = vision_dir / "config.json"
    if not _config_declares_arch(vision_cfg, _VISION_ARCH):
        raise ValueError(
            f"Sophon vision config must declare architectures=[{_VISION_ARCH!r}]"
        )

    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
    cache = _overlay_cache_dir()
    out_root = cache / f"sophon-thinker-vision-{digest}"
    merged = out_root / "thinker"
    if not (_config_has_vision(merged / "config.json") if (merged / "config.json").exists() else False) or not (
        (merged / "visual.safetensors").is_file()
    ):
        cache.mkdir(parents=True, exist_ok=True)
        _build_overlay(root, out_root)
    return str(out_root)


__all__ = ["resolve_sophon_thinker_vision"]
