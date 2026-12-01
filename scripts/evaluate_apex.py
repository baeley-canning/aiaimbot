"""Compare detector input sizes on a repeatable sample of the publisher's validation split.

Run from the repository root with python -m scripts.evaluate_apex.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
import requests

from visionlab.integrations.sdk import Perception
from visionlab.models.manager import pretrained_specs
from visionlab.tracking.matching import iou_matrix

REPO = "PSImera/apex_enemy_detect"
REV = "033a8b4f4da7f3b590f23ed72959d79780ddc8d6"


def fetch_sample(item, folder):
    path = Path(item["path"])
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
    for source in [path, Path("labels/val") / path.with_suffix(".txt").name]:
        response = requests.get(base + quote(source.as_posix()), timeout=60)
        response.raise_for_status()
        (folder / source.name).write_bytes(response.content)
    return folder / path.name


def score(result, labels):
    width, height = result.image_size
    classes = labels[:, 0]
    centers, sizes = labels[:, 1:3], labels[:, 3:5]
    truth = np.column_stack((centers - sizes / 2, centers + sizes / 2)) * [width, height, width, height]
    detections = result.detections
    matches = set()
    if len(truth) and len(detections):
        overlaps = iou_matrix(detections.xyxy, truth)
        for index in np.argsort(-detections.confidence):
            eligible = [j for j, label in enumerate(classes) if label == detections.class_id[index] and j not in matches]
            if eligible:
                best = max(eligible, key=lambda j: overlaps[index, j])
                if overlaps[index, best] >= 0.5:
                    matches.add(best)
    return np.array([len(matches), len(detections) - len(matches), len(truth) - len(matches)])


def evaluate(paths, spec, sizes):
    detector = Perception.from_spec(spec, tracker=None)
    try:
        for size in sizes:
            detector.pipeline.imgsz = size
            detector.process(cv2.imread(str(paths[0])))
            counts = np.zeros(3, dtype=int)
            times = []
            for path in paths:
                result = detector.process(cv2.imread(str(path)))
                labels = np.fromstring(path.with_suffix(".txt").read_text(), sep=" ").reshape(-1, 5)
                counts += score(result, labels)
                times.append(result.inference_ms)
            print(spec.display_name, size or "model default", "TP FP FN", counts.tolist(),
                  "ms median/p95", np.percentile(times, [50, 95]))
    finally:
        detector.close()


def main():
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/images/val?limit=1000"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    items = sorted(response.json(), key=lambda item: item["path"])
    assert len(items) == 984
    sample = [items[i] for i in np.random.default_rng(42).choice(len(items), 80, replace=False)]
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda item: fetch_sample(item, Path(tmp)), sample))
        for spec in pretrained_specs():
            if spec.name.startswith("Apex players"):
                evaluate(paths, spec, [None] if spec.mirror_inference else [640, 960, None])


if __name__ == "__main__":
    main()
