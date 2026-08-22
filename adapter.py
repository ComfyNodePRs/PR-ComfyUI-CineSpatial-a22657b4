"""Isolated model-runtime dispatcher for ComfyUI-CineSpatial.

Run this file outside ComfyUI's Python environment and point
``CINESPATIAL_ADAPTER_COMMAND`` at it. Each heavyweight model remains behind a
separate command so incompatible research dependencies never share ComfyUI's
interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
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
    "ground_visual_sources": "CINESPATIAL_VISUAL_COMMAND",
    "query_separate_event": "CINESPATIAL_AUDIOSEP_COMMAND",
}
MODEL_PATTERNS = {
    "bandit": ("bandit", "checkpoint-multi"),
    "whisper": ("whisper", "large-v3-turbo"),
    "talknet": ("talknet", "pretrain_talk"),
    "beats": ("beats_iter", "beats"),
    "audiosep": ("audiosep",),
    "grounding_dino": ("groundingdino", "grounding-dino"),
    "sam": ("sam2.1", "sam2", "hiera_small"),
}
REQUIRED_ARTIFACT_ROLES = {
    "separate_soundtrack": {"dialogue", "music", "effects", "separation_provenance"},
    "transcribe_align_dialogue": {"dialogue_alignment"},
    "detect_active_speaker": {"dialogue_alignment", "active_speaker_evidence"},
    "classify_audio_events": {"effects_evidence"},
    "ground_visual_sources": {"visual_evidence"},
    "query_separate_event": {"isolated_event", "parent_residual", "isolation_report"},
}
REQUIRED_PAYLOAD_FIELDS = {
    "separate_soundtrack": {"source_audio_path", "output_directory"},
    "transcribe_align_dialogue": {"dialogue_audio_path", "output_directory"},
    "detect_active_speaker": {"video_path", "dialogue_artifact_json", "output_directory"},
    "classify_audio_events": {"effects_audio_path", "output_directory"},
    "ground_visual_sources": {"video_path", "source_queries_json", "output_directory"},
    "query_separate_event": {
        "effects_audio_path", "query", "start_seconds", "end_seconds", "output_directory",
    },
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
    payload = value["payload"]
    missing = REQUIRED_PAYLOAD_FIELDS[operation] - payload.keys()
    if missing:
        raise ValueError(f"{operation} payload is missing required fields: {sorted(missing)}")
    output_root = Path(str(payload["output_directory"])).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if operation == "query_separate_event":
        start = float(payload["start_seconds"])
        end = float(payload["end_seconds"])
        if start < 0 or end <= start:
            raise ValueError("query isolation requires 0 <= start_seconds < end_seconds")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_response(
    operation: str, response: Any, output_directory: Path
) -> dict[str, Any]:
    if not isinstance(response, dict) or response.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"{operation} runner returned an invalid schema version")
    if response.get("operation") not in (None, operation):
        raise RuntimeError(f"{operation} runner returned a response for another operation")
    artifacts = response.get("artifacts")
    if not isinstance(artifacts, list):
        raise RuntimeError(f"{operation} runner returned no artifact list")
    by_role: dict[str, dict[str, Any]] = {}
    root = output_directory.resolve()
    for item in artifacts:
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            raise RuntimeError(f"{operation} runner returned an invalid artifact record")
        role = item["role"]
        if role in by_role:
            raise RuntimeError(f"{operation} runner returned duplicate artifact role: {role}")
        path = Path(str(item.get("path", ""))).expanduser().resolve()
        if root != path and root not in path.parents:
            raise RuntimeError(f"{operation} runner artifact escapes its output directory")
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"{operation} runner artifact is missing or empty: {role}")
        digest = _sha256(path)
        declared = item.get("sha256")
        if declared is not None and declared != digest:
            raise RuntimeError(f"{operation} runner artifact hash mismatch: {role}")
        item["path"] = str(path)
        item["sha256"] = digest
        item["size_bytes"] = path.stat().st_size
        by_role[role] = item
    missing = REQUIRED_ARTIFACT_ROLES[operation] - by_role.keys()
    if missing:
        raise RuntimeError(f"{operation} runner omitted required artifacts: {sorted(missing)}")
    response["operation"] = operation
    response["artifacts"] = [by_role[role] for role in sorted(by_role)]
    return response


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
        response = _validate_response(
            operation, response, Path(str(request["payload"]["output_directory"]))
        )
    response.setdefault("runtime", {})
    response["runtime"].update({
        "dispatcher": "ComfyUI-CineSpatial",
        "configured_by": variable,
        "models_present": {
            name: bool(path) for name, path in discover_models().items()
        },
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
