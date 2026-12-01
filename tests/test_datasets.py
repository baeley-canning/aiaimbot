from __future__ import annotations

import json

import cv2
import pytest
import yaml

from visionlab.core.project import Annotation, Project
from visionlab.datasets.analysis import (
    assign_splits,
    dataset_statistics,
    find_near_duplicates,
    validate_annotations,
)
from visionlab.datasets.formats import (
    DatasetError,
    build_training_dataset,
    export_coco,
    import_coco_dataset,
    import_yolo_dataset,
)
from visionlab.datasets.importer import import_folder, import_video
from tests.conftest import make_image


def test_training_export_layout(labeled_project, tmp_path):
    ds = build_training_dataset(labeled_project, tmp_path / "ds")
    data = yaml.safe_load(ds.data_yaml.read_text())
    assert data["names"] == ["Target", "Enemy", "Friendly"]
    assert data["train"] == "train/images" and data["val"] == "valid/images"
    assert sum(ds.counts.values()) == 20
    label_files = list((tmp_path / "ds").rglob("labels/*.txt"))
    assert len(label_files) == 20
    empty = [f for f in label_files if f.read_text().strip() == ""]
    assert len(empty) == 4  # negatives -> empty label files
    line = next(f for f in label_files if f.read_text().strip()).read_text().splitlines()[0].split()
    assert len(line) == 5 and 0.0 <= float(line[1]) <= 1.0


def test_unverified_excluded_by_default(labeled_project, tmp_path):
    p = labeled_project
    img = p.list_images(status="labeled")[0]
    p.add_annotation(Annotation(img.id, p.list_classes()[0].id, 1, 1, 20, 20, source="ai:x", verified=False))
    ds = build_training_dataset(p, tmp_path / "ds")
    assert sum(ds.counts.values()) == 19
    assert any("unreviewed" in w for w in ds.warnings)
    ds2 = build_training_dataset(p, tmp_path / "ds2", include_unverified=True)
    assert sum(ds2.counts.values()) == 20


def test_export_errors_are_explained(project, tmp_path):
    project.add_image_array(make_image(), "x.jpg")
    with pytest.raises(DatasetError, match="No images are ready"):
        build_training_dataset(project, tmp_path / "ds")


def test_coco_roundtrip(labeled_project, tmp_path):
    export_coco(labeled_project, tmp_path / "coco")
    jsons = list((tmp_path / "coco").rglob("_annotations.coco.json"))
    assert jsons
    data = json.loads(jsons[0].read_text())
    assert data["categories"][0]["id"] == 1
    fresh = Project.create(tmp_path / "p2", "fresh")
    total = 0
    for j in jsons:
        res = import_coco_dataset(fresh, j)
        total += len(res.added)
    assert total == 20
    assert fresh.annotation_total() == labeled_project.annotation_total()
    assert fresh.image_status_counts()["negative"] == 4
    fresh.close()


def test_yolo_import(labeled_project, tmp_path):
    build_training_dataset(labeled_project, tmp_path / "yolo")
    fresh = Project.create(tmp_path / "p3", "fresh yolo")
    res = import_yolo_dataset(fresh, tmp_path / "yolo")
    assert len(res.added) == 20
    assert fresh.annotation_total() == labeled_project.annotation_total()
    assert fresh.split_counts()["train"] > 0
    fresh.close()


def test_folder_and_video_import(project, tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    for i in range(5):
        cv2.imwrite(str(folder / f"f{i}.png"), make_image(seed=i))
    cv2.imwrite(str(folder / "dup.png"), make_image(seed=0))
    res = import_folder(project, folder)
    assert len(res.added) == 5 and len(res.duplicates) == 1

    video = tmp_path / "v.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(30):
        wr.write(make_image(160, 120, seed=100 + i))
    wr.release()
    res = import_video(project, video, every_n_frames=5, skip_similar=None)
    assert len(res.added) == 6


def test_video_import_samples_clean_recording_by_capture_time(project, tmp_path):
    from visionlab.inference.recording import LiveRecorder

    path = tmp_path / "clean.mp4"
    recorder = LiveRecorder(str(path))
    try:
        for i, timestamp in enumerate((0, .03, .08, .17, .34, .54, .55, .80, 1.02)):
            recorder.submit(make_image(64, 64, seed=i), None, timestamp)
            recorder._pending[-1].result()
    finally:
        recorder.close()

    result = import_video(project, path, target_fps=4, start_s=.08, end_s=.86, skip_similar=None)
    assert len(result.added) == 3
    assert {image.source for image in project.list_images()} == {
        "video:clean.mp4@2", "video:clean.mp4@4", "video:clean.mp4@7",
    }


def test_splits_and_stats(labeled_project):
    p = labeled_project
    p.set_split([im.id for im in p.list_images()], "unassigned")
    counts = assign_splits(p, 0.7, 0.2, 0.1, seed=1)
    assert sum(counts.values()) == 20 and counts["val"] >= 1
    stats = dataset_statistics(p)
    assert stats["class_boxes"]["Target"] == 16 and stats["class_boxes"]["Enemy"] == 8


def test_near_duplicates_and_validation(project):
    img = make_image(seed=5)
    a, _ = project.add_image_array(img, "a.jpg")
    b, _ = project.add_image_array(cv2.GaussianBlur(img, (3, 3), 0), "b.jpg", dedup=True)
    groups = find_near_duplicates(project, max_distance=10)
    assert any({a, b} <= set(g) for g in groups)
    cls = project.list_classes()[0].id
    project.add_annotation(Annotation(a, cls, 300, 200, 100, 100))  # outside a 320x240 image
    project.add_annotation(Annotation(a, cls, 10, 10, 1, 1))  # tiny
    rep = validate_annotations(project)
    assert rep.errors >= 1 and rep.warnings >= 1
