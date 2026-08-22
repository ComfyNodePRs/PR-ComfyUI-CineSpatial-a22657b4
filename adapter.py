"""Isolated model-runtime dispatcher for ComfyUI-CineSpatial.

Run this file outside ComfyUI's Python environment and point
``CINESPATIAL_ADAPTER_COMMAND`` at it. Each heavyweight model remains behind a
separate command so incompatible research dependencies never share ComfyUI's
interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any


SCHEMA_VERSION = "0.1"
OPERATION_COMMANDS = {
    "separate_soundtrack": "CINESPATIAL_BANDIT_COMMAND",
    "transcribe_align_dialogue": "CINESPATIAL_WHISPER_COMMAND",
    "detect_active_speaker": "CINESPATIAL_TALKNET_COMMAND",
    "classify_audio_events": "CINESPATIAL_BEATS_COMMAND",
    "query_separate_event": "CINESPATIAL_AUDIOSEP_COMMAND",
}
MODEL_PATTERNS = {
    "bandit": ("bandit", "checkpoint-multi"),
    "whisper": ("whisper", "large-v3-turbo"),
    "talknet": ("talknet", "pretrain_talk"),
    "beats": ("beats_iter", "beats"),
    "audiosep": ("audiosep",),
}


def _model_roots() -> list[Path]:
    configured = os.environ.get("CINESPATIAL_MODEL_ROOTS", "").strip()
    if configured:
        return [Path(value).expanduser().resolve() for value in configured.split(os.pathsep) if value]
    comfy_root = os.environ.get("COMFYUI_ROOT", "").strip()
    if not comfy_root:
        return []
    models = Path(comfy_root).expanduser().resolve() / "models"
    return [models / "cinespatial", models / "diffusion_models", models / "checkpoints"]


def discover_models() -> dict[str, str]:
    found = {name: "" for name in MODEL_PATTERNS}
    for root in _model_roots():
        if not root.is_dir():
            continue
        for candidate in root.rglob("*"):
            if not candidate.is_file():
                continue
            lowered = candidate.name.lower()
            for name, patterns in MODEL_PATTERNS.items():
                if not found[name] and any(pattern in lowered for pattern in patterns):
                    found[name] = str(candidate)
    return found


def _validate_request(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("expected a CineSpatial 0.1 request object")
    operation = value.get("operation")
    if operation not in OPERATION_COMMANDS:
        raise ValueError(f"unsupported CineSpatial operation: {operation!r}")
    if not isinstance(value.get("payload"), dict):
        raise ValueError("request payload must be an object")
    return value


def _run_operation(request: dict[str, Any]) -> dict[str, Any]:
    operation = request["operation"]
    variable = OPERATION_COMMANDS[operation]
    command = os.environ.get(variable, "").strip()
    if not command:
        raise RuntimeError(
            f"{variable} is not configured; {operation} cannot run. "
            "Install/configure that isolated model runtime or leave the operation disabled."
        )
    with tempfile.TemporaryDirectory(prefix=f"cinespatial-{operation}-") as directory:
        request_path = Path(directory) / "request.json"
        response_path = Path(directory) / "response.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        args = shlex.split(command) + ["--request", str(request_path), "--response", str(response_path)]
        result = subprocess.run(
            args, shell=False, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=int(os.environ.get("CINESPATIAL_MODEL_TIMEOUT_SECONDS", "3600")),
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "model runner failed").strip()[-2000:]
            raise RuntimeError(f"{operation} runner failed: {detail}")
        if not response_path.is_file():
            raise RuntimeError(f"{operation} runner did not create response.json")
        response = json.loads(response_path.read_text(encoding="utf-8"))
    if not isinstance(response, dict) or response.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"{operation} runner returned an invalid schema version")
    if response.get("operation") not in (None, operation):
        raise RuntimeError(f"{operation} runner returned a response for another operation")
    response["operation"] = operation
    response.setdefault("runtime", {})
    response["runtime"].update({
        "dispatcher": "ComfyUI-CineSpatial",
        "configured_by": variable,
        "models": discover_models(),
    })
    return response


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dispatch CineSpatial model operations")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        request = _validate_request(json.loads(args.request.read_text(encoding="utf-8")))
        response = _run_operation(request)
        args.response.parent.mkdir(parents=True, exist_ok=True)
        args.response.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as error:
        print(f"CineSpatial adapter error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
