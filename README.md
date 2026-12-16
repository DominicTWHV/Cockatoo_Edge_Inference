![hero](/assets/github/hero.png)

<h3 align="center">
  Cockatoo Edge Inference
</h3>

<p align="center">
  Lightweight edge inference server for text moderation with sigmoid and hybrid sigmoid + softmax heads
</p>

## Configuration

All settings live in the registry files under `core/registry/`.

**Model** (`core/registry/model.py`)

```python
model = "DominicTWHV/Constellation-One-Text/onnx/8-bit"
```

On startup the server checks whether the configured model has already been downloaded. If not, it pulls it once into `models/`, loads it, and starts serving. It uses the GPU when one is available and falls back to the CPU otherwise.

The format is `<user>/<repo>` with an optional subfolder after it:

| Value | Pulls | Runs on |
| --- | --- | --- |
| `cockatoo-dev/Constellation-One-Text` | Files in the repo root | torch (`model.safetensors`) |
| `cockatoo-dev/Constellation-One-Text/onnx/base` | Files in `onnx/base` | onnxruntime, FP32 |
| `cockatoo-dev/Constellation-One-Text/onnx/8-bit` | Files in `onnx/8-bit` | onnxruntime, INT8 (smallest, but also a little lossy) |
| `cockatoo-dev/Cherry-Cake-1213/model` | Files in `model` | torch (`model.safetensors`), hybrid head. Keep the `/model`, the repo root has no weights |

Only the files directly inside the chosen folder are downloaded. Subfolders are skipped. The backend is picked from the weights file it finds. The same file also holds the default per-label thresholds (keyed by `<user>/<repo>`), the max token length and the revision to pull.

**Hybrid-head models**

If the folder contains a `cmlw_meta.json`, the server reads these from it:

- **Softmax groups** (`label_groups`): labels in a group compete, so exactly one is active. All other labels stay independent sigmoids.
- **Thresholds**: the tuned per-label values. Entries for the same repo in `core/registry/model.py` win over them.
- **Max token length** (`max_token_length`): replaces `max_length` from the registry.

Models without this file are treated as plain sigmoid models.

**Server and auth** (`core/registry/server.py`)

| Setting | Default | Meaning |
| --- | --- | --- |
| `ServerConfigs.bind` | `0.0.0.0:8000` | Listen address |
| `ServerConfigs.max_batch` | `64` | Max texts per `/batch` request |
| `AuthConfigs.enabled` | `True` | Require an API key on inference routes |

**API keys** (`.env`)

```bash
cp example.env .env
```

Set up to 5 keys as `API_KEY_1` … `API_KEY_5`. Empty slots are ignored. If auth is enabled and no keys are set, the server refuses to start. Set `HF_TOKEN` only if the model repo is private or gated.

## Running

### Docker (recommended)

```bash
docker compose --profile gpu up -d --build   # NVIDIA GPU host (needs the NVIDIA Container Toolkit)
docker compose --profile cpu up -d --build   # CPU-only host
docker compose --profile gpu logs -f         # follow startup and the first model download
docker compose --profile gpu down            # stop
```

The model cache (`models/`) and logs (`logs/`) are mounted from the host, so restarts and rebuilds reuse the downloaded model. `core/registry/` is also mounted, so after editing it you only need `docker compose --profile <cpu|gpu> restart`.

### Without Docker

```bash
python3.12 -m venv venv
source venv/bin/activate # Windows: venv\Scripts\activate
pip install -r requirements-cpu.txt # or requirements-gpu.txt on an NVIDIA machine
cp example.env .env # then add your keys
python main.py
```

The server is ready when the log shows `Running on http://0.0.0.0:8000`.

## API

When auth is enabled, every route except `/health` needs:

```
Authorization: Bearer <one of your API keys>
```

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model": "DominicTWHV/Constellation-One-Text/onnx/8-bit",
  "backend": "onnx",
  "device": "CUDAExecutionProvider"
}
```

`device` is `CUDAExecutionProvider` or `CPUExecutionProvider` for ONNX models, and `cuda` or `cpu` for torch models.

### `POST /predict`

Classifies one text.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"text": "Congratulations! You won a $1000 gift card, click here to claim your prize now"}'
```

```json
{
  "text": "Congratulations! You won a $1000 gift card, click here to claim your prize now",
  "predictions": {
    "scam": 0.9985,
    "violence": 0.0007,
    "harassment": 0.0005,
    "hate_speech": 0.0012,
    "toxicity": 0.0007,
    "obscenity": 0.001
  },
  "positive_labels": ["scam"],
  "top_label": "scam",
  "max_score": 0.9985
}
```

- `predictions` holds an independent 0–1 score for every label (multi-label, so the scores don't add up to 1).
- `positive_labels` lists the labels whose score is at or above their threshold.
- `top_label` and `max_score` give the highest-scoring label, even if it is below its threshold.

### `POST /batch`

Classifies up to `max_batch` texts in one pass.

```bash
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"texts": ["I will kill you, you worthless idiot", "Have a lovely day, see you at lunch!"]}'
```

```json
{
  "count": 2,
  "results": [
    {
      "text": "I will kill you, you worthless idiot",
      "predictions": {"scam": 0.0034, "violence": 0.6101, "harassment": 0.9702, "hate_speech": 0.8412, "toxicity": 0.9644, "obscenity": 0.9812},
      "positive_labels": ["harassment", "hate_speech", "toxicity", "obscenity"],
      "top_label": "obscenity",
      "max_score": 0.9812
    },
    {
      "text": "Have a lovely day, see you at lunch!",
      "predictions": {"scam": 0.0009, "violence": 0.0002, "harassment": 0.0002, "hate_speech": 0.0002, "toxicity": 0.0006, "obscenity": 0.0002},
      "positive_labels": [],
      "top_label": "scam",
      "max_score": 0.0009
    }
  ]
}
```

### Hybrid-head responses

Models with softmax groups, such as Cherry Cake, return an extra `groups` field with the winning label of each group (shortened here):

```json
{
  "text": "I will kill you, you worthless idiot",
  "predictions": {"harassment": 1.0, "harassment_severity_0": 0.0, "harassment_severity_1": 0.0067, "harassment_severity_2": 0.3568, "harassment_severity_3": 0.6364, "threats": 0.9951},
  "positive_labels": ["harassment", "threats", "unsafe"],
  "top_label": "harassment",
  "max_score": 1.0,
  "groups": {"harassment_severity": "harassment_severity_3", "threats_severity": "threats_severity_2", "severity_overall": "severity_overall_3"}
}
```

- `predictions` covers every label. Scores inside one group add up to 1.
- `positive_labels`, `top_label` and `max_score` only consider the independent labels. Use them to decide whether a category applies, then read its severity from `groups`.
- Grouped labels are picked by highest score, so `threshold` has no effect on them.

### Thresholds

`threshold` is optional on both `/predict` and `/batch`, and only affects `positive_labels`:

| Request | Effect |
| --- | --- |
| Omitted | Uses the model's default per-label thresholds (see [Configuration](#configuration)) |
| `"threshold": 0.3` | Uses 0.3 for every label |
| `"threshold": {"toxicity": 0.9}` | Uses 0.9 for toxicity and the model's defaults for the rest |

### Errors

| Status | Body | Cause |
| --- | --- | --- |
| `400` | `{"error": "expected 1-64 non-empty strings"}` | Missing or empty `text`, `texts` not a list, or too many texts |
| `400` | `{"error": "threshold must be a number or a {label: number} map"}` | Malformed `threshold` |
| `401` | `{"error": "unauthorized"}` | Missing or wrong API key |