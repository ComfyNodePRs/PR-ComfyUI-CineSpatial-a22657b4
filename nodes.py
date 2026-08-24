"""Dependency-light CineSpatial node contracts.

Heavy model execution is delegated to the fixed loopback CineSpatial runner
service. The Registry package never launches programs or accepts a caller-
supplied execution target.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import uuid
from typing import Any
from urllib import error, request


SCHEMA_VERSION = "0.1"
CHANNEL_ORDER = ["FL", "FR", "FC", "LFE", "SL", "SR"]
RUNNER_ORIGIN = "http://127.0.0.1:8199"
RUNNER_API = f"{RUNNER_ORIGIN}/v1"
RUNNER_TIMEOUT_SECONDS = 3600


def _runner_json(path: str, payload: dict[str, Any] | None = None, *, timeout: int = 5) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    call = request.Request(
        f"{RUNNER_API}/{path.lstrip('/')}", data=body,
        method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(call, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
    except (error.URLError, TimeoutError, json.JSONDecodeError) as failure:
        raise RuntimeError("CineSpatial runner service is unavailable or invalid") from failure
    if not isinstance(value, dict):
        raise RuntimeError("CineSpatial runner service returned a non-object response")
    return value


def _run_adapter(operation: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = _runner_json(
        f"operations/{operation}",
        {"schema_version": SCHEMA_VERSION, "operation": operation, "payload": payload},
        timeout=RUNNER_TIMEOUT_SECONDS,
    )
    if response.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("CineSpatial runner returned an unsupported schema version")
    if response.get("operation") != operation:
        raise RuntimeError("CineSpatial runner returned an operation mismatch")
    return response


def _worker_output_directory(operation: str) -> tuple[Path, Path]:
    try:
        import folder_paths
        root = Path(folder_paths.get_output_directory()).resolve()
    except ImportError:
        root = Path(tempfile.gettempdir()).resolve() / "cinespatial-worker-output"
    destination = root / "cinespatial" / operation / uuid.uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    return root, destination


def _publish_artifact_references(
    response: dict[str, Any], output_root: Path, operation_directory: Path
) -> dict[str, Any]:
    published = []
    for item in response.get("artifacts", []):
        path = Path(str(item.get("path", ""))).resolve()
        if operation_directory != path and operation_directory not in path.parents:
            raise RuntimeError("CineSpatial runner returned an artifact outside its operation directory")
        relative_parent = path.parent.relative_to(output_root)
        public = {key: value for key, value in item.items() if key != "path"}
        public["worker_ref"] = {
            "filename": path.name,
            "subfolder": relative_parent.as_posix(),
            "type": "output",
        }
        published.append(public)
    response["artifacts"] = published
    return response


def _resolve_worker_input(value: str) -> str:
    """Resolve an uploaded ComfyUI input name without requiring a server path."""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    try:
        import folder_paths
    except ImportError:
        return value
    input_root = Path(folder_paths.get_input_directory()).resolve()
    resolved = (input_root / path).resolve()
    if input_root != resolved and input_root not in resolved.parents:
        raise ValueError("CineSpatial worker input escapes the ComfyUI input directory")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return str(resolved)


def runtime_health_report() -> dict[str, Any]:
    """Return lightweight runner/model readiness without loading any model."""
    operations = {
        "separate_soundtrack", "transcribe_align_dialogue", "detect_active_speaker",
        "classify_audio_events", "ground_visual_sources", "query_separate_event",
    }
    models = {"bandit", "whisper", "talknet", "beats", "audiosep", "grounding_dino", "sam"}
    try:
        remote = _runner_json("health", timeout=3)
        if remote.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError("runner health schema mismatch")
        remote_operations = remote.get("operation_runners", {})
        remote_models = remote.get("models", {})
        return {
            "schema_version": SCHEMA_VERSION,
            "adapter_configured": bool(remote.get("service_ready")),
            "operation_runners": {
                name: remote_operations.get(name) is True for name in sorted(operations)
            },
            "models": {name: remote_models.get(name) is True for name in sorted(models)},
        }
    except RuntimeError:
        return {
            "schema_version": SCHEMA_VERSION,
            "adapter_configured": False,
            "operation_runners": {name: False for name in sorted(operations)},
            "models": {name: False for name in sorted(models)},
        }


class CineSpatialWorkerHealth:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("health_json",)
    FUNCTION = "inspect"
    CATEGORY = "CineSpatial/Diagnostics"
    OUTPUT_NODE = True

    def inspect(self):
        return (json.dumps(runtime_health_report(), indent=2),)


class _AdapterNode:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("artifact_json",)
    FUNCTION = "execute"
    CATEGORY = "CineSpatial/AI Worker"
    OUTPUT_NODE = True
    OPERATION = ""

    def execute(self, **kwargs):
        kwargs = {
            key: _resolve_worker_input(value)
            if key.endswith("_path") and isinstance(value, str) else value
            for key, value in kwargs.items()
        }
        output_root, operation_directory = _worker_output_directory(self.OPERATION)
        kwargs["output_directory"] = str(operation_directory)
        response = _run_adapter(self.OPERATION, kwargs)
        response = _publish_artifact_references(
            response, output_root, operation_directory
        )
        return (json.dumps(response, separators=(",", ":")),)


class CineSpatialBanditSeparate(_AdapterNode):
    OPERATION = "separate_soundtrack"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_audio_path": ("STRING", {"default": ""})}}


class CineSpatialTranscribeAlignDialogue(_AdapterNode):
    OPERATION = "transcribe_align_dialogue"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"dialogue_audio_path": ("STRING", {"default": ""})},
                "optional": {"expected_language": ("STRING", {"default": ""}),
                             "expected_text": ("STRING", {"default": ""})}}


class CineSpatialDetectActiveSpeaker(_AdapterNode):
    OPERATION = "detect_active_speaker"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_path": ("STRING", {"default": ""}),
                             "dialogue_artifact_json": ("STRING", {"multiline": True})}}


class CineSpatialClassifyAudioEvents(_AdapterNode):
    OPERATION = "classify_audio_events"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"effects_audio_path": ("STRING", {"default": ""})},
                "optional": {"candidate_intervals_json": ("STRING", {"multiline": True, "default": "[]"})}}


class CineSpatialGroundVisualSources(_AdapterNode):
    OPERATION = "ground_visual_sources"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_path": ("STRING", {"default": ""}),
            "source_queries_json": ("STRING", {"multiline": True, "default": "[]"}),
        }}


class CineSpatialQuerySeparateEvent(_AdapterNode):
    OPERATION = "query_separate_event"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"effects_audio_path": ("STRING", {"default": ""}),
                             "query": ("STRING", {"default": ""}),
                             "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0}),
                             "end_seconds": ("FLOAT", {"default": 1.0, "min": 0.0})}}


class CineSpatialValidateArtifact:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"artifact_json": ("STRING", {"multiline": True})}}

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("normalized_json", "valid")
    FUNCTION = "validate"
    CATEGORY = "CineSpatial/Artifacts"

    def validate(self, artifact_json: str):
        value = json.loads(artifact_json)
        if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Expected a CineSpatial 0.1 JSON object")
        return (json.dumps(value, separators=(",", ":"), sort_keys=True), True)


NODE_CLASS_MAPPINGS = {
    "CineSpatialWorkerHealth": CineSpatialWorkerHealth,
    "CineSpatialBanditSeparate": CineSpatialBanditSeparate,
    "CineSpatialTranscribeAlignDialogue": CineSpatialTranscribeAlignDialogue,
    "CineSpatialDetectActiveSpeaker": CineSpatialDetectActiveSpeaker,
    "CineSpatialClassifyAudioEvents": CineSpatialClassifyAudioEvents,
    "CineSpatialGroundVisualSources": CineSpatialGroundVisualSources,
    "CineSpatialQuerySeparateEvent": CineSpatialQuerySeparateEvent,
    "CineSpatialValidateArtifact": CineSpatialValidateArtifact,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    key: key.replace("CineSpatial", "CineSpatial · ") for key in NODE_CLASS_MAPPINGS
}
