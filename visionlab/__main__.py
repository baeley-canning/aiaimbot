"""``python -m visionlab`` launches the desktop application; ``--headless-check`` verifies the install."""
from __future__ import annotations

import sys


def main() -> int:
    if "--headless-check" in sys.argv:
        from visionlab.hardware.gpu import detect_hardware

        rep = detect_hardware()
        print(f"VisionLab environment check\n  python {rep.python}\n  torch {rep.torch_version} (CUDA {rep.torch_cuda_version}, "
              f"available={rep.cuda_available})")
        for g in rep.gpus:
            print(f"  GPU {g.index}: {g.name} {g.total_mb / 1024:.1f} GB, compute {g.compute_capability}, driver {g.driver_version}")
        print(f"  ONNX Runtime {rep.onnxruntime_version}: {', '.join(rep.ort_providers)}")
        for w in rep.warnings:
            print(f"  WARNING: {w}")
        return 0
    from visionlab.ui.app import main as ui_main

    return ui_main()


if __name__ == "__main__":
    sys.exit(main())
