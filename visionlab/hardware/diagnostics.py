"""Hardware diagnostics that prove which execution backends actually work on this machine."""
from __future__ import annotations

import importlib.util
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


def test_onnxruntime(prefer_cuda: bool = True) -> dict[str, Any]:
    """Build a tiny conv net in ONNX, run it and report the provider ONNX Runtime really used."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    w = np.random.default_rng(0).standard_normal((16, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), helper.make_node("Relu", ["c"], ["y"])],
        "vl_diag", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 256, 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 256, 256])],
        initializer=[helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten().tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = min(model.ir_version, 10)
    path = Path(tempfile.gettempdir()) / "visionlab_ort_diag.onnx"
    onnx.save(model, str(path))
    if prefer_cuda and hasattr(ort, "preload_dlls"):
        try:
            import torch  # noqa: F401

            ort.preload_dlls()
        except Exception:
            pass
    providers = (["CUDAExecutionProvider"] if prefer_cuda and "CUDAExecutionProvider" in ort.get_available_providers() else []) + \
        ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(path), so, providers=providers)
    x = np.random.default_rng(1).standard_normal((1, 3, 256, 256)).astype(np.float32)
    sess.run(None, {"x": x})
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"x": x})
    ms = (time.perf_counter() - t0) / 20 * 1000
    return {"onnxruntime": ort.__version__, "available": ort.get_available_providers(), "requested": providers,
            "active": sess.get_providers()[0], "ms_per_run": round(ms, 3)}


def tensorrt_status() -> dict[str, Any]:
    has_py = importlib.util.find_spec("tensorrt") is not None
    out: dict[str, Any] = {"python_package": has_py}
    if has_py:
        import tensorrt  # type: ignore[import-not-found]

        out["version"] = tensorrt.__version__
    else:
        out["note"] = ("TensorRT is optional. Without it, YOLO26 '.engine' export and the ONNX Runtime TensorRT provider are "
                       "unavailable; ONNX Runtime CUDA and PyTorch FP16 still use the GPU.")
    return out
