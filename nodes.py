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
        models = {
            "bandit": _find_model(("bandit", "checkpoint-multi")),
            "whisper": _find_model(("whisper",)),
            "talknet": _find_model(("talknet", "pretrain_talk")),
            "beats": _find_model(("beats_iter", "beats")),
            "audiosep": _find_model(("audiosep",)),
        }
        report = {
            "schema_version": SCHEMA_VERSION,
            "adapter_configured": bool(os.environ.get("CINESPATIAL_ADAPTER_COMMAND", "").strip()),
            "operation_runners": {
                "separate_soundtrack": bool(os.environ.get("CINESPATIAL_BANDIT_COMMAND", "").strip()),
                "transcribe_align_dialogue": bool(os.environ.get("CINESPATIAL_WHISPER_COMMAND", "").strip()),
                "detect_active_speaker": bool(os.environ.get("CINESPATIAL_TALKNET_COMMAND", "").strip()),
                "classify_audio_events": bool(os.environ.get("CINESPATIAL_BEATS_COMMAND", "").strip()),
                "query_separate_event": bool(os.environ.get("CINESPATIAL_AUDIOSEP_COMMAND", "").strip()),
            },
            "model_roots": [str(p) for p in _model_roots()],
            "models": models,
        }
        return (json.dumps(report, indent=2),)


class _AdapterNode:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("artifact_json",)
    FUNCTION = "execute"
    CATEGORY = "CineSpatial/AI Worker"
    OUTPUT_NODE = True
    OPERATION = ""

    def execute(self, **kwargs):
        response = _run_adapter(self.OPERATION, kwargs)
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
    "CineSpatialQuerySeparateEvent": CineSpatialQuerySeparateEvent,
    "CineSpatialValidateArtifact": CineSpatialValidateArtifact,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    key: key.replace("CineSpatial", "CineSpatial · ") for key in NODE_CLASS_MAPPINGS
}
