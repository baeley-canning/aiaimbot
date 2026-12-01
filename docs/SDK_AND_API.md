# Python SDK and local API

## Python SDK (in-process)

```python
from visionlab.integrations.sdk import Perception

perception = Perception.from_weights(
    r"C:\Users\<you>\VisionLabData\projects\<project>\runs\<run>\train\weights\best.pt",
    tracker="bytetrack",          # bytetrack | botsort | sort | centroid | None
    predictor="kalman_cv",        # any key of visionlab.prediction.PREDICTORS (not 'ridge') | None
    conf=0.25, horizons=[0.25, 0.5, 1.0])

result = perception.process(frame_bgr, timestamp=time_s)   # numpy HxWx3 BGR
for t in result.tracks:          # TrackOutput: track_id, box (xyxy), label, confidence, velocity (px/s), observed
    preds = result.predictions.get(t.track_id, [])          # Prediction: x, y, cov, sigma, vx, vy, ax, ay, horizon
payload = result.to_dict()       # JSON-ready
perception.close()               # frees GPU memory
```

Other constructors: `Perception.pretrained("rfdetr", "nano")`, `Perception.from_spec(ModelSpec(...))`.
RF-DETR checkpoints (`checkpoint_best_total.pth`) and exported `.onnx` files work the same way.

Single components can be used directly: `visionlab.models.manager.get_model_manager().acquire(spec)` (detector),
`visionlab.tracking.create_tracker(key, config)`, `visionlab.prediction.create_predictor(key)`.

## Local API (HTTP + WebSocket, 127.0.0.1 only)

Start from the Integrations page, or:

```
"%LOCALAPPDATA%\VisionLab\venv\Scripts\python.exe" -m visionlab.integrations.api_server --weights best.pt --port 8765
```

Interactive OpenAPI docs: `http://127.0.0.1:8765/docs`.

| Method | Path | Body / params | Returns |
|---|---|---|---|
| GET | `/health` | - | status, loaded model, backend, class names |
| GET | `/models` | - | pretrained architectures |
| POST | `/load` | JSON `{"architecture": "yolo26", "weights": "...", "variant": "n", "device": "auto"}` | health |
| POST | `/detect` | JPEG/PNG body (or multipart field `image`); `conf`, `imgsz`, `prompt` | `detections[]` with `box`, `confidence`, `class_id`, `label` |
| POST | `/track` | image body; `session_id`, `conf`, `tracker`, `predictor`, `timestamp` | frame result: detections, tracks (id, box, centre, velocity, state) and predictions per track |
| POST | `/reset` | `session_id` | resets a tracking session |
| GET | `/groundtruth` | - | latest game ground-truth frame (if the receiver runs) |
| WS | `/ws?tracker=bytetrack&predictor=kalman_cv&conf=0.25` | binary JPEG/PNG frames | one JSON result per frame |

Python client: `visionlab.integrations.client.VisionLabClient("http://127.0.0.1:8765").track(frame)`.

Example (C#, HttpClient):

```csharp
var http = new HttpClient();
var content = new ByteArrayContent(File.ReadAllBytes("frame.jpg"));
content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("image/jpeg");
var json = await (await http.PostAsync("http://127.0.0.1:8765/track?session_id=game", content)).Content.ReadAsStringAsync();
```

The WebSocket is the lowest-overhead option for continuous frames (no HTTP request per frame).
