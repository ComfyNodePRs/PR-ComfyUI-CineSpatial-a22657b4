"""Dependency-light CineSpatial node contracts.

Heavy model execution is delegated to a separately configured adapter command.
This prevents Bandit, TalkNet, BEATs, Whisper and AudioSep dependency sets from
contaminating ComfyUI's Python environment.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import uuid
from typing import Any


SCHEMA_VERSION = "0.1"
CHANNEL_ORDER = ["FL", "FR", "FC", "LFE", "SL", "SR"]


def _comfy_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_roots() -> list[Path]:
    root = _comfy_root() / "models"
    return [root / "cinespatial", root / "diffusion_models", root / "checkpoints"]


def _find_model(patterns: tuple[str, ...]) -> str:
    for root in _model_roots():
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and any(p in path.name.lower() for p in patterns):
                return str(path)
    return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_adapter(operation: str, payload: dict[str, Any]) -> dict[str, Any]:
    command = os.environ.get("CINESPATIAL_ADAPTER_COMMAND", "").strip()
    if not command:
        raise RuntimeError(
            "CINESPATIAL_ADAPTER_COMMAND is not configured. The CineSpatial "
            "node is registered, but its isolated model runtime is unavailable."
        )
    with tempfile.TemporaryDirectory(prefix="cinespatial-comfy-") as tmp:
        request_path = Path(tmp) / "request.json"
        response_path = Path(tmp) / "response.json"
        request_path.write_text(
            json.dumps({"schema_version": SCHEMA_VERSION, "operation": operation, "payload": payload}),
            encoding="utf-8",
        )
        args = shlex.split(command) + ["--request", str(request_path), "--response", str(response_path)]
        result = subprocess.run(args, shell=False, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "adapter failed").strip()
            raise RuntimeError(f"CineSpatial adapter failed for {operation}: {message[-2000:]}")
        if not response_path.is_file():
            raise RuntimeError("CineSpatial adapter did not create its declared response artifact")
        response = json.loads(response_path.read_text(encoding="utf-8"))
        if response.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError("CineSpatial adapter returned an unsupported schema version")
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
    models = {
        "bandit": _find_model(("bandit", "checkpoint-multi")),
        "whisper": _find_model(("whisper", "large-v3-turbo")),
        "talknet": _find_model(("talknet", "pretrain_talk")),
        "beats": _find_model(("beats_iter", "beats")),
        "audiosep": _find_model(("audiosep",)),
        "grounding_dino": _find_model(("groundingdino", "grounding-dino")),
        "sam": _find_model(("sam2.1", "sam2", "hiera_small")),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "adapter_configured": bool(os.environ.get("CINESPATIAL_ADAPTER_COMMAND", "").strip()),
        "operation_runners": {
            "separate_soundtrack": bool(os.environ.get("CINESPATIAL_BANDIT_COMMAND", "").strip()),
            "transcribe_align_dialogue": bool(os.environ.get("CINESPATIAL_WHISPER_COMMAND", "").strip()),
            "detect_active_speaker": bool(os.environ.get("CINESPATIAL_TALKNET_COMMAND", "").strip()),
            "classify_audio_events": bool(os.environ.get("CINESPATIAL_BEATS_COMMAND", "").strip()),
            "ground_visual_sources": bool(os.environ.get("CINESPATIAL_VISUAL_COMMAND", "").strip()),
            "query_separate_event": bool(os.environ.get("CINESPATIAL_AUDIOSEP_COMMAND", "").strip()),
        },
        "models": models,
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
