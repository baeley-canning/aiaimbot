# Integrating VisionLab with your own game

There are two independent channels. Keep them separate - that separation is what lets you measure how good the
vision pipeline is.

| Channel | Data | Use |
|---|---|---|
| **Perception** (SDK / local API) | rendered frames -> detections, track ids, velocities, predictions | what a vision-only agent or tool would "see" |
| **Ground truth** (UDP feed) | what the engine *knows*: ids, classes, positions, velocities | evaluation, trajectory datasets, prediction research |

Tracking Studio supports hold-to-aim relative mouse movement for a selected Windows game window in your own
offline builds. Screen capture and the selected foreground window must be on the same monitor.

## Ground-truth protocol

UDP datagrams to `127.0.0.1:9876` (port configurable in Settings), one UTF-8 JSON object each:

```json
{"frame": 1234, "t": 20.56, "space": "screen",
 "objects": [{"id": 7, "class": "Enemy", "x": 410.0, "y": 220.5, "w": 32, "h": 48, "vx": 120.0, "vy": -3.5}]}
```

* `x, y` = object centre. Use `"space": "screen"` (pixels, comparable with vision output) or `"world"`.
* `w, h, vx, vy` are optional. `t` is seconds (any monotonic clock).
* Start the receiver on the Integrations page ("Send test data" simulates two objects), then
  "Save trajectories to project" - they appear in the Prediction Laboratory with source `game_gt`.

### Unity (C#)

```csharp
using System.Net.Sockets; using System.Text; using UnityEngine;
public class VisionLabGroundTruth : MonoBehaviour {
    UdpClient udp = new UdpClient(); public Camera cam; int frame;
    void LateUpdate() {
        var sb = new StringBuilder("{\"frame\":" + frame++ + ",\"t\":" + Time.time.ToString("F4", System.Globalization.CultureInfo.InvariantCulture) + ",\"space\":\"screen\",\"objects\":[");
        var targets = FindObjectsByType<Tracked>(FindObjectsSortMode.None);
        for (int i = 0; i < targets.Length; i++) {
            Vector3 p = cam.WorldToScreenPoint(targets[i].transform.position);
            if (p.z < 0) continue;
            sb.Append($"{{\"id\":{targets[i].GetInstanceID()},\"class\":\"{targets[i].label}\",\"x\":{p.x:F1},\"y\":{Screen.height - p.y:F1}}},");
        }
        if (sb[sb.Length - 1] == ',') sb.Length--;
        var bytes = Encoding.UTF8.GetBytes(sb.Append("]}").ToString());
        udp.Send(bytes, bytes.Length, "127.0.0.1", 9876);
    }
}
```

### Unreal (C++)

Use `FUdpSocketBuilder` to create a socket once, build the JSON with `FString::Printf` from
`UGameplayStatics::ProjectWorldToScreen` positions each tick, and `Socket->SendTo` an `FInternetAddr` for
127.0.0.1:9876.

### Godot (GDScript)

```gdscript
var udp := PacketPeerUDP.new()
func _ready(): udp.connect_to_host("127.0.0.1", 9876)
func _process(_d):
    var objs = []
    for n in get_tree().get_nodes_in_group("tracked"):
        var p = get_viewport().get_camera_3d().unproject_position(n.global_position)
        objs.append({"id": n.get_instance_id(), "class": n.label, "x": p.x, "y": p.y})
    udp.put_packet(JSON.stringify({"frame": Engine.get_process_frames(), "t": Time.get_ticks_msec() / 1000.0, "objects": objs}).to_utf8_buffer())
```

### Python tools

```python
from visionlab.integrations.groundtruth import GroundTruthSender
tx = GroundTruthSender(9876)
tx.send(frame, t, [{"id": 1, "class": "Enemy", "x": 410, "y": 220}])
```

## Evaluating tracking against your game

Record a video of a test scene together with ground truth, then write `<video>.gt.json`:
`{"fps": 60, "frames": [[[id, class_index, [x1, y1, x2, y2]], ...], ...]}` (the example generator writes this
format). The Tracking Studio's "Compare trackers" then reports exact MOTA, IDF1 and ID switches for every tracker.

## Perception from the game

Send rendered frames (e.g. a downscaled `RenderTexture` readback) to `ws://127.0.0.1:8765/ws` as JPEG bytes and
read one JSON result per frame (`docs/SDK_AND_API.md`). Expect roughly 15-25 ms of end-to-end latency per frame
on the RTX 5060 for nano-sized models; use the predictions' horizon to compensate for that latency.
