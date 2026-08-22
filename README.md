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
CINESPATIAL_AUDIOSEP_COMMAND=...  # optional; disabled unless evaluated
```

Every runner receives `--request <json> --response <json>`, must return a
CineSpatial `0.1` response, and runs in its own dependency environment. Missing
commands fail explicitly; model success is never inferred from a filename.

## Installation

Install this repository using ComfyUI Nodes Manager's Git URL installer, then
restart or reload the managed worker. Verify node registration through
`/object_info` before submitting workflows.

## License

Apache-2.0. Model weights retain their respective upstream licenses.
