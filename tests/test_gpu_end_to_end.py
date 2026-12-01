"""End-to-end workflow on real hardware: example data -> training subprocess -> registered model -> perception
pipeline -> benchmark. Run with:  pytest -m gpu   (needs a CUDA GPU; downloads yolo26n.pt (~5 MB) once)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.slow,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from visionlab.examples.synthetic import create_example_project
    from visionlab.training.service import TrainingConfig, run_training_blocking

    root = tmp_path_factory.mktemp("e2e")
    project = create_example_project(root, n_images=60, with_video=True)
    events = []
    cfg = TrainingConfig(name="e2e yolo26n", architecture="yolo26", variant="n", epochs=2, imgsz=416, batch=8, workers=0,
                         patience=0, checkpoint_period=1)
    run_id = run_training_blocking(project, cfg, on_event=events.append, timeout=900)
    yield project, run_id, events
    project.close()


def test_training_streams_metrics_and_registers_model(trained):
    project, run_id, events = trained
    run = project.get_run(run_id)
    assert run.status == "completed", run.error
    epochs = [e for e in events if e["type"] == "epoch"]
    assert [e["epoch"] for e in epochs] == [1, 2]  # no duplicate "final validation" epoch
    assert {"train_loss", "map50", "map50_95", "precision", "recall"} <= set(epochs[-1]["metrics"])
    assert any(e["type"] == "batch" for e in events)
    models = project.list_models()
    assert models and models[0].source_run_id == run_id and models[0].class_names == project.class_names()


def test_perception_pipeline_on_video(trained):
    import cv2

    from visionlab.integrations.sdk import Perception

    project, _, _ = trained
    m = project.list_models()[0]
    # a 2-epoch / 60-image model is weak: use a low threshold - this test checks the pipeline, not accuracy
    perc = Perception.from_weights(m.weights_path, tracker="bytetrack", predictor="kalman_cv", conf=0.01)
    cap = cv2.VideoCapture(str(project.resolve(project.get_meta("demo_video"))))
    results = []
    for i in range(60):
        ok, frame = cap.read()
        assert ok
        results.append(perc.process(frame, timestamp=i / 30))
    cap.release()
    assert "CUDA" in perc.backend
    assert sum(len(r.detections) for r in results) > 0
    assert all(r.inference_ms > 0 for r in results)
    perc.close()


def test_benchmark_worker(trained):
    from visionlab.benchmarking.runner import BenchmarkConfig, run_benchmark_blocking
    from visionlab.models.manager import project_specs

    project, _, _ = trained
    cfg = BenchmarkConfig(name="e2e", models=[project_specs(project)[0].to_dict()], source="test", resolutions=[None],
                          warmup=2, max_images=20)
    res = run_benchmark_blocking(project, cfg)
    assert not res[0].get("error"), res[0]
    run = res[0]["runs"][0]
    assert run["fps"] > 0 and 0 <= run["map50"] <= 1
    assert project.list_benchmarks()
