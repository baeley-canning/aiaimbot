from __future__ import annotations

import pytest

from visionlab.core.project import Annotation, Project
from visionlab.core.project_io import export_project, import_project
from tests.conftest import make_image


def test_create_and_reopen(project, tmp_path):
    assert project.name == "Test Project"
    assert project.class_names() == ["Target", "Enemy", "Friendly"]
    root = project.root
    project.close()
    again = Project.open(root)
    assert again.class_names() == ["Target", "Enemy", "Friendly"]
    assert any(h["action"] == "project.created" for h in again.history())
    again.close()


def test_class_crud(project):
    c = project.add_class("Vehicle")
    with pytest.raises(ValueError):
        project.add_class("vehicle")  # case-insensitive uniqueness
    project.rename_class(c.id, "Car")
    assert "Car" in project.class_names()
    project.reorder_classes([c.id] + [x.id for x in project.list_classes() if x.id != c.id])
    assert project.class_names()[0] == "Car"
    assert project.class_index_map()[c.id] == 0


def test_image_dedup_and_status_transitions(project):
    img = make_image()
    image_id, reason = project.add_image_array(img, "a.jpg")
    assert reason == "added"
    dup, reason = project.add_image_array(img, "b.jpg")
    assert dup is None and reason == "duplicate"
    rec = project.get_image(image_id)
    assert rec.status == "unlabeled" and rec.width == 320 and rec.height == 240

    cls = project.list_classes()[0].id
    a = Annotation(image_id, cls, 10, 10, 30, 30)
    project.add_annotation(a)
    assert project.get_image(image_id).status == "labeled"

    ai = Annotation(image_id, cls, 100, 100, 30, 30, source="ai:test", confidence=0.4, verified=False)
    project.add_annotation(ai)
    assert project.get_image(image_id).status == "review"  # unverified AI suggestion blocks training
    project.verify_image(image_id)
    assert project.get_image(image_id).status == "labeled"

    for x in project.get_annotations(image_id):
        project.delete_annotation(x.id)
    assert project.get_image(image_id).status == "unlabeled"
    project.mark_negative(image_id)
    assert project.get_image(image_id).status == "negative"
    project.add_annotation(Annotation(image_id, cls, 5, 5, 10, 10))
    assert project.get_image(image_id).status == "labeled"


def test_mark_negative_refuses_with_boxes(project):
    image_id, _ = project.add_image_array(make_image(), "a.jpg")
    project.add_annotation(Annotation(image_id, project.list_classes()[0].id, 1, 1, 5, 5))
    with pytest.raises(ValueError):
        project.mark_negative(image_id)
    project.mark_negative(image_id, clear_existing=True)
    assert project.get_annotations(image_id) == []


def test_delete_class_cascades(labeled_project):
    p = labeled_project
    enemy = p.class_by_name("Enemy")
    removed = p.delete_class(enemy.id)
    assert removed == 8
    assert "Enemy" not in p.class_names()


def test_resize_scales_annotations(project):
    image_id, _ = project.add_image_array(make_image(800, 600), "big.jpg")
    project.add_annotation(Annotation(image_id, project.list_classes()[0].id, 100, 100, 200, 100))
    assert project.resize_image_in_place(image_id, 400)
    rec = project.get_image(image_id)
    assert (rec.width, rec.height) == (400, 300)
    a = project.get_annotations(image_id)[0]
    assert a.x == pytest.approx(50) and a.w == pytest.approx(100)


def test_export_import_roundtrip(labeled_project, tmp_path):
    archive = export_project(labeled_project, tmp_path / "backup")
    assert archive.exists()
    imported = import_project(archive, tmp_path / "imported")
    assert imported.summary()["images"] == 20
    assert imported.annotation_total() == labeled_project.annotation_total()
    assert imported.class_names() == labeled_project.class_names()
    imported.close()


def test_runs_and_models_registry(project, tmp_path):
    run_dir = project.runs_dir / "r1"
    run_dir.mkdir()
    rid = project.create_run("r1", "yolo26", "n", {"epochs": 3}, run_dir)
    project.update_run(rid, status="completed", metrics={"map50": 0.5}, best_weights=run_dir / "best.pt")
    run = project.get_run(rid)
    assert run.status == "completed" and run.metrics["map50"] == 0.5
    assert run.best_weights == "runs/r1/best.pt"  # stored relative -> project stays relocatable
    mid = project.register_model("m", "yolo26", "n", run_dir / "best.pt", ["a"], 640, {"map50": 0.5}, rid)
    m = project.get_model(mid)
    assert m.class_names == ["a"] and m.weights_path.endswith("best.pt")
