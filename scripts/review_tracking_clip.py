"""Replay marked gameplay frames through the same detector and tracker used by Tracking Studio.

python -m scripts.review_tracking_clip --case latest --compare
python -m scripts.review_tracking_clip --case doorway --compare
python -m scripts.review_tracking_clip --case earlier --compare
python -m scripts.review_tracking_clip --case gameplayqa --compare

Point coverage describes localization of a marked player. It does not verify a character's identity.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import requests

from visionlab.integrations.sdk import Perception
from visionlab.models.manager import ModelSpec, pretrained_specs


@dataclass(frozen=True)
class Replay:
    filename: str
    sha256: str
    thumbnail: tuple[int, int]
    segments: tuple[tuple[int, int], ...]
    points: dict[int, tuple[int, int]]
    map_frames: tuple[int, int] | None = None
    recap_frames: tuple[int, int] | None = None
    single_target: bool = False


CLIPS = {
    "doorway": Replay(
        "annotated_20261126_203645.mp4", "644131e9884b4973edc522788adff40fc3847139b191b680f1ae4788245c70e1",
        (1920, 1080), ((845, 904), (1530, 1581)),
        dict(enumerate([
            (1031, 526), (930, 516), (923, 489), (930, 476), (960, 510),
            (1088, 557), (1180, 594), (1203, 550), (1183, 520), (1119, 493),
            (977, 489), (970, 456), (1038, 466), (1072, 486), (930, 597),
            (892, 560), (821, 557), (869, 554), (1092, 547),
        ], start=1554)),
        recap_frames=(845, 904),
        single_target=True,
    ),
    "latest": Replay(
        "annotated_20261125_211908.mp4", "6689f19aa1d2fb5da36eaadee47d9ea62b9efad61a8b61bf0248eaf8070171c4",
        (440, 248), ((150, 180), (880, 946)),
        {899: (210, 124), 900: (210, 125), 901: (222, 121), 903: (224, 131), 905: (218, 132),
         906: (218, 132), 907: (209, 134), 909: (194, 141), 911: (235, 133), 913: (210, 140),
         915: (207, 131), 916: (191, 133), 917: (201, 132), 918: (209, 132), 919: (205, 130),
         920: (208, 121), 935: (196, 115), 939: (207, 123), 942: (231, 125), 943: (308, 130)},
        (150, 180),
    ),
    "earlier": Replay(
        "annotated_20261125_205834.mp4", "0c6697d846c69df64d65776fc8484891ace30c64dc505627036e1bee5ec2837a",
        (480, 270), ((1135, 1215), (2695, 2755)),
        {1150: (384, 139), 1165: (335, 140), 1180: (235, 130), 1215: (208, 124),
         2710: (120, 105), 2755: (365, 133)},
    ),
    "gameplayqa": Replay(
        "s_i47_v1_Apex_m2oaUiUe83U.mp4", "187a028673a90b7386d90207d6bcc3a33f30289cd605885f0d957c311d3946a8",
        (400, 225), ((532, 623), (680, 718)),
        {547: (201, 111), 553: (201, 119), 559: (220, 122), 565: (190, 123), 571: (186, 130),
         577: (179, 135), 583: (176, 128), 589: (264, 113), 595: (150, 117), 607: (114, 147),
         613: (201, 140), 619: (197, 137), 691: (195, 107), 697: (209, 123), 703: (204, 110),
         709: (190, 114), 715: (199, 118)},
    ),
}


def covers(boxes, x, y):
    return any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in boxes)


def evaluate(path: Path, fixture: Replay, spec: ModelSpec):
    model = Perception.from_spec(spec, tracker="bytetrack", predictor=None)
    detected, tracked = [], []
    ids: Counter[int] = Counter()
    map_hits = 0
    recap_tracks = 0
    timings = []
    try:
        with av.open(str(path)) as video:
            video.streams.video[0].thread_type = "AUTO"
            segments = iter(fixture.segments)
            start, end = next(segments)
            last_read = -1
            for i, decoded in enumerate(video.decode(video=0)):
                if i < start:
                    continue
                if i == start:
                    model.reset()
                frame = decoded.to_ndarray(format="bgr24")
                tick = time.perf_counter()
                result = model.process(frame, decoded.time)
                if i >= start + 5:
                    timings.append(1000 * (time.perf_counter() - tick))
                w, h = result.image_size
                dets = result.detections
                boxes = [box for box, label in zip(dets.xyxy, dets.labels) if label == "enemy"]
                if i in fixture.points:
                    px, py = fixture.points[i]
                    x, y = px * w / fixture.thumbnail[0], py * h / fixture.thumbnail[1]
                    matches = [t.track_id for t in result.tracks if t.observed and t.label == "enemy"
                               and covers([t.box], x, y)]
                    if covers(boxes, x, y):
                        detected.append(i)
                    if matches:
                        tracked.append(i)
                        ids.update(matches)
                if fixture.map_frames and fixture.map_frames[0] <= i <= fixture.map_frames[1]:
                    map_hits += any((l + r) / 2 < w * .16 and (t + b) / 2 < h * .28 for l, t, r, b in boxes)
                if fixture.recap_frames and fixture.recap_frames[0] <= i <= fixture.recap_frames[1]:
                    recap_tracks += len(result.tracks)
                last_read = i
                if i == end:
                    next_segment = next(segments, None)
                    if next_segment is None:
                        break
                    start, end = next_segment
            if last_read != end:
                raise ValueError(f"Could not read through frame {end} from {path}")
        n = len(fixture.points)
        print(f"{spec.display_name}: detected {len(detected)}/{n}, tracked {len(tracked)}/{n}; "
              f"median / p95 processing ms {np.percentile(timings, [50, 95]).round(1).tolist()}")
        print("  missed track marks:", sorted(fixture.points.keys() - set(tracked)))
        if fixture.map_frames:
            print("  frames with an enemy box centered in the minimap region:", map_hits)
        if fixture.single_target:
            print("  observed tracks covering the marked player (ID and frame count):", ids.most_common())
        if fixture.recap_frames:
            print("  total confirmed track outputs across the recap:", recap_tracks)
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, nargs="?")
    parser.add_argument("--case", choices=CLIPS, default="latest")
    parser.add_argument("--compare", action="store_true", help="Run previous, single-view and mirrored-pair presets.")
    args = parser.parse_args()
    fixture = CLIPS[args.case]
    with TemporaryDirectory() as tmp:
        path = args.clip or Path.home() / fixture.filename
        if args.case == "gameplayqa" and args.clip is None and not path.exists():
            path = Path(tmp) / fixture.filename
            base = ("https://huggingface.co/datasets/wangyz1999/GameplayQA/resolve/"
                    "5b54f66f72d81e3416cf669a7ca68ca8c82c85e8/annotation/project-batch1/videos/")
            with requests.get(base + fixture.filename, stream=True, timeout=60) as resp, path.open("wb") as out:
                resp.raise_for_status()
                for chunk in resp.iter_content(1024 * 1024):
                    out.write(chunk)
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != fixture.sha256:
            raise SystemExit("Recording does not match the selected annotations.")
        specs = [s for s in pretrained_specs() if s.name.startswith("Apex players")]
        if not specs:
            raise SystemExit("Apex player weights are missing.")
        if args.compare:
            specs.insert(0, replace(specs[0], name="960 px single view without HUD filtering",
                                    imgsz=960, filter_apex_minimap=False))
        for spec in specs if args.compare else specs[:1]:
            evaluate(path, fixture, spec)


if __name__ == "__main__":
    main()
