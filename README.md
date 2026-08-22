# ComfyUI-CineSpatial

Owned, API-oriented ComfyUI nodes for CineSpatial's cinematic 5.1 analysis
worker. ComfyUI is an execution engine; the CineSpatial Studio UI and
deterministic renderer live outside this package.

## Nodes

- `CineSpatialWorkerHealth`
- `CineSpatialBanditSeparate`
- `CineSpatialTranscribeAlignDialogue`
- `CineSpatialDetectActiveSpeaker`
- `CineSpatialClassifyAudioEvents`
- `CineSpatialGroundVisualSources`
- `CineSpatialQuerySeparateEvent`
- `CineSpatialValidateArtifact`

## Safety boundary

The package registers without installing heavyweight or mutually incompatible
research dependencies into ComfyUI. Model operations call an isolated runner
configured through `CINESPATIAL_ADAPTER_COMMAND` and fail explicitly when it is
not configured. They never fabricate output artifacts.

The health node searches these existing model roots without moving files:

1. `ComfyUI/models/cinespatial`
2. `ComfyUI/models/diffusion_models`
3. `ComfyUI/models/checkpoints`

Release 0.1.3 exposes authenticated `GET /cinespatial/health`. It reports
only lightweight adapter, runner, and model readiness; it does not load a model
or disclose this information through CineSpatial Studio. The orchestrator uses
the report to avoid treating node registration alone as proof that inference is
ready.

## Isolated runtime configuration

Run `adapter.py` in a small Python environment outside ComfyUI and configure
the node pack to call it:

```text
CINESPATIAL_ADAPTER_COMMAND=python /path/to/ComfyUI-CineSpatial/adapter.py
COMFYUI_ROOT=/path/to/ComfyUI
```

The dispatcher then calls one separately managed runner per model:

```text
CINESPATIAL_BANDIT_COMMAND=...    # required for soundtrack separation
CINESPATIAL_WHISPER_COMMAND=...   # required for dialogue timing
CINESPATIAL_TALKNET_COMMAND=...   # required for active-speaker evidence
CINESPATIAL_BEATS_COMMAND=...     # required for effects classification
CINESPATIAL_VISUAL_COMMAND=...    # required for structured Grounding-DINO/SAM tracks
CINESPATIAL_AUDIOSEP_COMMAND=...  # optional; disabled unless evaluated
```

Every runner receives `--request <json> --response <json>`, must return a
CineSpatial `0.1` response, and runs in its own dependency environment. The
request contains an operation-scoped `output_directory`. Responses must list
the exact required artifact roles for that operation. Every file is confined to
that directory, checked for non-zero length, and SHA-256 verified. The node then
replaces absolute paths with downloadable ComfyUI output references. Missing
commands, roles, files, or mismatched hashes fail explicitly; model success is
never inferred from registration or a filename.

Required artifact roles:

```text
separate_soundtrack:       dialogue, music, effects, separation_provenance
transcribe_align_dialogue: dialogue_alignment
detect_active_speaker:     dialogue_alignment, active_speaker_evidence
classify_audio_events:     effects_evidence
ground_visual_sources:     visual_evidence
query_separate_event:      isolated_event, parent_residual, isolation_report
```

## Installation

Install this repository using ComfyUI Nodes Manager's Git URL installer, then
restart or reload the managed worker. Verify node registration through
`/object_info` before submitting workflows.

## License

Apache-2.0. Model weights retain their respective upstream licenses.
