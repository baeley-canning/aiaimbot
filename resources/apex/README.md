# Apex player detection

The VisionLab model picker lists **Apex players · YOLOv8 Nano**. Select it in Detection Studio and open `validation.png` as an image source to reproduce the smoke test. Its two class labels are `enemy` and `mate`.

**Apex players · YOLOv8 Nano (mirrored pair)** processes the frame and a horizontal reflection together. It combines
same-class boxes and discounts detections seen in only one view. The single-view preset uses a 1152 px inference
size and the mirrored pair uses 960 px. Both presets filter boxes on the standard minimap and skip detections
when the Death Recap tab is active. These HUD checks depend on the standard layout.

### Replay-tuned model

Select **Apex players · Replay tuned** in Tracking Studio. This checkpoint fine-tunes the bundled Nano on
180 labeled publisher images and 26 visually reviewed background crops from two November 28 recordings.
Training used 7 epochs at 640 px, batch size 8, seed 59, AdamW, and an initial learning rate of 0.001.
The bundled file's SHA-256 is `d1cc38d85e91beb98a94e3a4803aab82d61f458586f48fa38ce94f760ba536b7`.

For 1920×1080 frames on CUDA FP16, Replay tuned uses ONNX Runtime CUDA graphs at the 1152 px default size
and the 1600 px detail size. The graph uses fixed buffers and transfers the small prediction tensor to the CPU
for box suppression. If graph capture is unavailable, the default path tries regular CUDA ONNX and the detail
path uses the PyTorch checkpoint. CPU, FP32 and other frame dimensions use the checkpoint.

| Export | SHA-256 |
| --- | --- |
| `apex_replay_tuned_1080p_fp16.onnx` | `16c5308499633a1593c78795f3716e155602fcc8c71c138f6f8dac5cba9e4ee5` |
| `apex_replay_tuned_1080p_detail_fp16.onnx` | `1984dfb5c6f1f50ad1209f3fa6b3cb984f454e3ef716826efc7f9120572032db` |

The 7:29 p.m. recording was withheld from training. On three marked encounters from it, the replay-tuned preset
covered 24 of 25 player observations under one ID per encounter, including all eight scoped observations.
The original single-view preset covered 10 of 25. The later rooftop encounter adds 9 of 10 observations under
one ID, for 33 of 35 across both holdout recordings. The replay-tuned preset tracks both players in six of
seven marked frames of the two-player fight. Both keep distinct IDs, and the second player is first confirmed
on the next marked frame. Three replays with the live inference budget also tracked both in six of seven.
The preset produces zero tracks on the 27 marked prop points, 18 spectator-screen frames and 10 results-screen frames.

Run `python -m scripts.product_replay` with the VisionLab interpreter to reproduce the comparison. It verifies
the source recordings against `replay_suite.json` and uses one-to-one point assignment, so one oversized box
can only receive credit for one player. Only manually marked players and props contribute to these counts.
Add `--require "Replay tuned"` to return a nonzero exit status when that preset misses any replay gate.
Add `--details` to include per-player detection confidence at the tracker input and the matched track ID. The
`--suite` option accepts an independent manifest, such as `resources/apex/replay_clean_suite.json` for the pinned
GameplayQA clip saved as `vl-gameplayqa-i47.mp4`. Its two marked encounters contain 12 observations without
VisionLab graphics. Replay tuned tracked 8 of them, with one ID per encounter.

Replay tuned can confirm small, lower-confidence player boxes when several distinct recent frames agree on
position and class. Two corroborating frames can confirm a second player while the first remains observed.
During an ambiguous reacquisition, the tracker compares the candidate's height and score as well as its position.
After a brief gap, a matching observed box can keep its existing track ID. On the promotional
footage named in `replay_aether_suite.json`, the update increased coverage from 8/10 to 10/10 in the unscoped
exchange and from 0/10 to 9/10 in the scoped exchange, with one ID per exchange. The source has Aether's graphics
already drawn onto the video, so those results describe this diagnostic replay. [Original clip](https://x.com/wyf1/status/2124617518941982911)

### Newer Aether clips

`replay_aether_followup_suite.json` pins two more public videos. At 11.4–12.3 seconds in the v1.3 demo, Aether's
display shows a lock on a small scoped target at all ten sampled times. The v1.5 demo supplies a separate indoor
crossing at 43.45–44.35 seconds. The marks were placed manually on the edited video frames. The overlay and other
effects are part of those frames. [v1.3 demo](https://x.com/wyf1/status/2125439343074705511) · [v1.5 demo](https://x.com/wyf1/status/2126256671077110115)

| VisionLab preset | Scoped stairway | Indoor crossing |
| --- | ---: | ---: |
| YOLOv8 Nano | 2/10 | 10/10 |
| YOLOv8 Nano (mirrored pair) | 0/10 | 9/10 |
| Previous Replay tuned default | 0/10 | 10/10 |
| Current Replay tuned default | 10/10 | 10/10 |
| Replay tuned at 1920 px | 10/10 | 8/10 |

On the release replay, the 1920 px override tracked both players in zero of seven overlap frames and matched
props as players four times in that scene. The shipping default covered six of seven with zero matches on
those props.

For a replay, place the two downloads under the filenames recorded in the manifest and run
`python -m scripts.product_replay --suite resources/apex/replay_aether_followup_suite.json --recordings <folder>`.
Add `--model "Replay tuned" --input-size 1920` to reproduce the last row. The public videos are encoded at 60 FPS.
Their on-screen performance readouts and lock indicators describe what the vendor chose to show. Measuring
end-to-end response requires synchronized input and output timestamps.

`replay_aether_continuity_suite.json` scores 55 consecutive source frames from the same scoped passage, using
positions interpolated between the ten hand marks as a reference path. The previous default covered 2 frames.
The current default covers 50 under one ID. Its longest gap is two frames, with a median box-center error of
5.1 px on matched frames relative to that reference path. Three replays with the 32 ms inference budget covered
48, 48 and 49 frames under one ID with a longest gap of three frames. Use the same replay command with the
continuity manifest to reproduce the uncapped measurement. [Source clip](https://x.com/wyf1/status/2125439343074705511)

At the default 1080p CUDA FP16 settings, Replay tuned can check nearby small-player detections at a higher input
resolution. It can also check a recent wide observation when the base detector loses it, keeping a compact
same-class box inside the previous observation under the established track ID. If an established player still
has no matching observation in a crowded scene, a lower input resolution can recover it when the candidate
agrees with the track's recent position and size. A separate center crop checks for small players at native
pixel density when the full-frame result has no confident central observation. A full frame at native size can
retry a missed crop when the candidate matches an established track. Each extra pass in live capture starts
when its timing estimate fits the 32 ms inference budget. Offline replays run without this budget by default.

For training footage, choose **Record video → Clean footage**. VisionLab pauses its game-screen overlay during
that recording. **Dataset Manager → Import → Video (extract frames)** samples by each frame's presentation time.
The completion message contains the recording location and the achieved rate. Live captures also save a
`.performance.json` profile with processed and encoded frame counts, recorded FPS, median and p95 stage timings,
and whether settings changed during the run. Screen profiles include the configured capture FPS limit and the
capture backends used in the timing sample. Whole-monitor capture on Windows tries Desktop Duplication (DXGI)
and falls back to MSS when DXGI is unavailable. Windows Tracking Studio saves the synchronized `.mouse.csv`
next to the video. Compact mode skips hidden preview rendering while clean recording continues.
The game-screen overlay, Tracking Studio preview, and newly annotated tracking recordings draw boxes for
confirmed tracks with current observations. Raw detector candidates remain available in **Diagnostics → Detections**.
The live overlay labels track IDs and highlights the selected track with corner brackets and its current state.
The preview uses the same brackets. Annotated recordings show ID boxes without trajectory trails or velocity arrows.
When live perception is busy, the built-in preview updates less often. Each processed frame still goes to the tracker
and is submitted to the recorder when recording is enabled. Live profiles count preview frames and high-detail passes.
With Assassin's Creed Shadows running on the RTX 5060, two 600-frame paced 1080p playback runs recorded at
31.34 and 31.60 FPS with preview rendering and the clean encoder enabled. Both encoded every processed frame.
The live budget allowed 60 and 63 detail passes. The benchmark looped a local footage segment as the capture
input. Two later 1080p screen captures covering gameplay and focus changes recorded at 29.83 and 31.88 FPS
with zero encoder drops. Both used Clean footage, which pauses the game-screen overlay.

**Test aim** includes simulated hip-fire and scoped passes at 50, 100 and 150 m. They exercise the tracker and
controller with known scene positions. Measuring a live game's camera response requires a test build with
known ranges and a visible camera response synchronized with the mouse trace.
During a hold, an established target can stay selected up to 20% beyond the acquisition radius. A detection
gap of up to 240 ms preserves its ID for reacquisition. Movement requires a fresh observation.

### Doorway regression

Run `python -m scripts.review_tracking_clip --case doorway --compare` to replay the 8:36 p.m. recording from
November 26. It checks 19 consecutive frames with a manually marked player and 60 frames spanning the Death Recap
screen. Using the same mirrored detections, the original tracker covered the player in 7 of 19 frames across
two IDs. The updated tracker covered the player in 14 of 19 frames under one ID. The HUD filter reduced
confirmed track outputs during the recap to zero.

### November 25 replay results

A hit means an enemy box covered a manually marked visible player. A tracking hit also requires an observation on
that frame. These samples do not establish identity continuity or whole-match accuracy.

| Clip | Marks | Single-view detections / tracks | Mirrored detections / tracks |
| --- | ---: | ---: | ---: |
| Local 21:19 recording | 20 | 14 / 9 | 16 / 14 |
| Local 20:58 recording | 6 | 6 / 4 | 6 / 4 |
| GameplayQA clip i47 | 17 | 10 / 7 | 10 / 8 |

Use `python -m scripts.review_tracking_clip --case latest --compare` with the VisionLab interpreter. The other cases
are `earlier` and `gameplayqa`. The latter downloads one pinned [GameplayQA recording](https://huggingface.co/datasets/wangyz1999/GameplayQA/blob/5b54f66f72d81e3416cf669a7ca68ca8c82c85e8/annotation/project-batch1/videos/s_i47_v1_Apex_m2oaUiUe83U.mp4)
to a temporary directory. The local recordings already contain overlays. The independent recording has no VisionLab annotations.

On 80 labeled publisher validation images, both presets matched 89 boxes and missed 4 at 0.50 IoU and 0.25 confidence.
The single-view preset produced 3 false boxes and the mirrored preset produced 5. Run `python -m scripts.evaluate_apex`
to repeat the benchmark. On the local 21:19 replay, median processing time was 10.4 ms for single view and 22.7 ms
for the mirrored pair. These figures cover inference and tracking on decoded frames.

PSImera published the [weights and model card](https://huggingface.co/PSImera/apex_enemy_detect/tree/b1eace4c25fbdeb88d3d6b34097e9c01f684f776). The downloaded Nano checkpoint has SHA-256 `4eb86b7047ba0256474f4aea81731e135d683f55bc7396d866ebb87e9e7b70e0`.

The unmodified validation image and YOLO annotation come from [PSImera’s dataset](https://huggingface.co/datasets/PSImera/apex_enemy_detect), distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original validation basename is `Apex Legends 2025.08.09 - 18.37.39.02.DVR-00.02.03.017-00.02.12.267-seg1_frame0000283`. Game imagery belongs to its respective owners.
