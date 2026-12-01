"""Hardware diagnostics: report, live GPU charts, compute benchmark and backend verification."""
from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QTextBrowser

from visionlab.hardware.diagnostics import tensorrt_status, test_onnxruntime
from visionlab.hardware.gpu import detect_hardware, run_compute_benchmark
from visionlab.ui import theme
from visionlab.ui.pages.base import BasePage
from visionlab.ui.widgets import Card, SeriesPlot, page_header
from visionlab.ui.workers import run_task


class HardwarePage(BasePage):
    key = "hardware"

    def __init__(self, state: Any) -> None:
        super().__init__(state)
        lay = self.scroll_container()
        lay.addWidget(page_header("Hardware diagnostics", "What VisionLab detects, and proof of which execution backends "
                                                          "actually run on this machine."))
        row = QHBoxLayout()
        for label, fn in [("Re-detect hardware", self.detect), ("GPU compute benchmark", self.bench),
                          ("Test ONNX Runtime CUDA", self.test_ort), ("TensorRT status", self.test_trt)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        rep = Card("System report")
        self.report = QTextBrowser()
        self.report.setMinimumHeight(330)
        self.report.setStyleSheet(f"background: {theme.PANEL}; border: none;")
        rep.add(self.report)
        lay.addWidget(rep)
        tests = Card("Backend tests")
        self.tests = QTextBrowser()
        self.tests.setMinimumHeight(130)
        self.tests.setStyleSheet(f"background: {theme.PANEL}; border: none;")
        tests.add(self.tests)
        lay.addWidget(tests)
        charts = QHBoxLayout()
        self.util = SeriesPlot("GPU utilisation / VRAM", "%", maxlen=300)
        self.util.plot.setYRange(0, 100)
        self.thermal = SeriesPlot("Temperature / power", "C / W", maxlen=300)
        charts.addWidget(self.util)
        charts.addWidget(self.thermal)
        lay.addLayout(charts)
        self._t = 0
        self._tests: list[str] = []
        state.gpuSample.connect(self._on_gpu)

    def refresh(self) -> None:
        if not self.report.toPlainText():
            self.detect()

    def detect(self) -> None:
        run_task(self, detect_hardware, on_done=self._show_report)

    def _show_report(self, r: Any) -> None:
        gpus = "".join(
            f"<tr><td>GPU {g.index}</td><td><b>{g.name}</b> · {g.total_mb / 1024:.1f} GB ({g.free_mb / 1024:.1f} GB free) · compute "
            f"{g.compute_capability} · driver {g.driver_version} (CUDA {g.cuda_driver_version}) · power limit {g.power_limit_w or 0:.0f} W"
            f"</td></tr>" for g in r.gpus) or "<tr><td>GPU</td><td>none detected</td></tr>"
        pk = " · ".join(f"{k} {v}" for k, v in r.packages.items() if v)
        warn = "".join(f"<p style='color:{theme.WARNING}'>{w}</p>" for w in r.warnings)
        self.report.setHtml(f"""
        <table cellpadding=4>
        <tr><td>OS</td><td>{r.os}</td></tr>
        <tr><td>CPU</td><td>{r.cpu_name} · {r.cpu_cores} cores / {r.cpu_threads} threads</td></tr>
        <tr><td>RAM</td><td>{r.ram_total_gb} GB ({r.ram_available_gb} GB available)</td></tr>
        {gpus}
        <tr><td>PyTorch</td><td>{r.torch_version} · CUDA runtime {r.torch_cuda_version} · CUDA available: <b>{r.cuda_available}</b>
            · cuDNN {r.cudnn_version}</td></tr>
        <tr><td>Kernel archs</td><td>{', '.join(r.torch_arch_list)}</td></tr>
        <tr><td>Precision</td><td>FP16 {'yes' if r.fp16_supported else 'no'} · BF16 {'yes' if r.bf16_supported else 'no'}</td></tr>
        <tr><td>ONNX Runtime</td><td>{r.onnxruntime_version} · providers: {', '.join(r.ort_providers)}</td></tr>
        <tr><td>TensorRT</td><td>{r.tensorrt_version or 'not installed (optional)'}</td></tr>
        <tr><td>Python</td><td>{r.python}</td></tr>
        <tr><td>Packages</td><td>{pk}</td></tr>
        </table>{warn}""")

    def _add_test(self, html: str) -> None:
        self._tests.insert(0, html)
        self.tests.setHtml("<br>".join(self._tests))

    def bench(self) -> None:
        run_task(self, run_compute_benchmark, "cuda:0", title="Running matrix-multiply benchmark...", cancellable=False,
                 on_done=lambda res: self._add_test("<b>Compute benchmark</b> (4096x4096 matmul): " +
                                                    " · ".join(f"{k.upper()} {v} TFLOPS" for k, v in res.items())))

    def test_ort(self) -> None:
        def done(res: dict[str, Any]) -> None:
            ok = res["active"] == "CUDAExecutionProvider"
            col = theme.SUCCESS if ok else theme.WARNING
            self._add_test(f"<b>ONNX Runtime {res['onnxruntime']}</b>: requested {res['requested']} -> "
                           f"<span style='color:{col}'>active provider <b>{res['active']}</b></span> · {res['ms_per_run']} ms/run")

        run_task(self, test_onnxruntime, True, title="Testing ONNX Runtime...", on_done=done,
                 on_error=lambda m, t: self._add_test(f"<span style='color:{theme.DANGER}'>ONNX Runtime test failed: {m}</span>"))

    def test_trt(self) -> None:
        st = tensorrt_status()
        self._add_test("<b>TensorRT</b>: " + (f"installed ({st['version']})" if st["python_package"] else st["note"]))

    def _on_gpu(self, s: Any) -> None:
        if s is None or not self.isVisible():
            return
        self._t += 1
        self.util.append("utilisation %", self._t, s.utilization, theme.ACCENT)
        self.util.append("VRAM %", self._t, s.memory_percent, theme.ACCENT_2)
        self.thermal.append("temperature C", self._t, s.temperature_c, theme.WARNING)
        self.thermal.append("power W", self._t, s.power_w, theme.SUCCESS)
