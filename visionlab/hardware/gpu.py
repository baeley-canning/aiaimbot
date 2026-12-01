"""GPU / CUDA detection and live monitoring.

NVML (``nvidia-ml-py``) is used for system-wide utilisation and VRAM numbers - this matters because other
applications (games, browsers, Discord...) also occupy VRAM, and PyTorch's own allocator statistics only
see this process. PyTorch is imported lazily so the module stays cheap to import.
"""
from __future__ import annotations

import gc
import logging
import os
import platform
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

log = logging.getLogger(__name__)

_nvml_lock = threading.Lock()
_nvml_ready: bool | None = None


def _nvml():
    """Initialise NVML once; returns the pynvml module or None."""
    global _nvml_ready
    with _nvml_lock:
        if _nvml_ready is False:
            return None
        try:
            import pynvml  # provided by nvidia-ml-py

            if not _nvml_ready:
                pynvml.nvmlInit()
                _nvml_ready = True
            return pynvml
        except Exception as exc:  # no NVIDIA driver / library
            log.debug("NVML unavailable: %s", exc)
            _nvml_ready = False
            return None


@dataclass
class GPUSample:
    timestamp: float
    utilization: float  # percent
    memory_used_mb: float
    memory_total_mb: float
    temperature_c: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    process_memory_mb: float | None = None  # this process (torch allocator), if torch is loaded

    @property
    def memory_free_mb(self) -> float:
        return self.memory_total_mb - self.memory_used_mb

    @property
    def memory_percent(self) -> float:
        return 100.0 * self.memory_used_mb / self.memory_total_mb if self.memory_total_mb else 0.0


@dataclass
class GPUInfo:
    index: int
    name: str
    total_mb: float
    free_mb: float
    compute_capability: str | None = None
    driver_version: str | None = None
    cuda_driver_version: str | None = None
    power_limit_w: float | None = None


@dataclass
class HardwareReport:
    os: str
    python: str
    cpu_name: str
    cpu_cores: int
    cpu_threads: int
    ram_total_gb: float
    ram_available_gb: float
    torch_version: str | None = None
    torch_cuda_version: str | None = None
    cuda_available: bool = False
    cudnn_version: int | None = None
    torch_arch_list: list[str] = field(default_factory=list)
    fp16_supported: bool = False
    bf16_supported: bool = False
    gpus: list[GPUInfo] = field(default_factory=list)
    onnxruntime_version: str | None = None
    ort_providers: list[str] = field(default_factory=list)
    tensorrt_version: str | None = None
    packages: dict[str, str | None] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def best_device(self) -> str:
        return "cuda:0" if self.cuda_available else "cpu"


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def detect_hardware() -> HardwareReport:
    import psutil

    vm = psutil.virtual_memory()
    report = HardwareReport(
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        python=sys.version.split()[0],
        cpu_name=cpu_name(),
        cpu_cores=psutil.cpu_count(logical=False) or 0,
        cpu_threads=psutil.cpu_count(logical=True) or 0,
        ram_total_gb=round(vm.total / 1024**3, 1),
        ram_available_gb=round(vm.available / 1024**3, 1),
    )
    for pkg in ("torch", "torchvision", "ultralytics", "rfdetr", "transformers", "onnxruntime-gpu", "onnxruntime",
                "onnx", "PySide6", "opencv-python", "numpy", "tensorrt"):
        report.packages[pkg] = _pkg_version(pkg)

    # --- PyTorch / CUDA
    try:
        import torch

        report.torch_version = torch.__version__
        report.torch_cuda_version = torch.version.cuda
        report.cuda_available = bool(torch.cuda.is_available())
        report.cudnn_version = torch.backends.cudnn.version() if report.cuda_available else None
        if report.cuda_available:
            report.torch_arch_list = list(torch.cuda.get_arch_list())
            major, minor = torch.cuda.get_device_capability(0)
            report.fp16_supported = major >= 6
            report.bf16_supported = bool(torch.cuda.is_bf16_supported())
            arch = f"sm_{major}{minor}"
            if report.torch_arch_list and arch not in report.torch_arch_list:
                report.warnings.append(
                    f"This PyTorch build has no kernels for {arch}. Install a build with CUDA >= 12.8 for RTX 50-series."
                )
        elif report.torch_cuda_version is None:
            report.warnings.append("PyTorch is a CPU-only build - training will be very slow. Re-run install.ps1.")
    except Exception as exc:
        report.warnings.append(f"PyTorch could not be imported: {exc}")

    # --- NVML
    nv = _nvml()
    if nv is not None:
        try:
            driver = nv.nvmlSystemGetDriverVersion()
            cuda_drv = nv.nvmlSystemGetCudaDriverVersion_v2()
            for i in range(nv.nvmlDeviceGetCount()):
                h = nv.nvmlDeviceGetHandleByIndex(i)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                try:
                    cc = "%d.%d" % nv.nvmlDeviceGetCudaComputeCapability(h)
                except Exception:
                    cc = None
                try:
                    plimit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
                except Exception:
                    plimit = None
                report.gpus.append(GPUInfo(
                    index=i, name=_s(nv.nvmlDeviceGetName(h)), total_mb=mem.total / 1024**2, free_mb=mem.free / 1024**2,
                    compute_capability=cc, driver_version=_s(driver),
                    cuda_driver_version=f"{cuda_drv // 1000}.{(cuda_drv % 1000) // 10}", power_limit_w=plimit,
                ))
        except Exception as exc:
            report.warnings.append(f"NVML query failed: {exc}")
    elif report.cuda_available:
        import torch

        free, total = torch.cuda.mem_get_info(0)
        report.gpus.append(GPUInfo(0, torch.cuda.get_device_name(0), total / 1024**2, free / 1024**2))

    # --- ONNX Runtime
    try:
        import onnxruntime as ort

        report.onnxruntime_version = ort.__version__
        report.ort_providers = list(ort.get_available_providers())
    except Exception as exc:
        report.warnings.append(f"ONNX Runtime unavailable: {exc}")
    report.tensorrt_version = _pkg_version("tensorrt")
    if not report.gpus:
        report.warnings.append("No NVIDIA GPU detected - VisionLab will run on the CPU.")
    return report


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


class GPUMonitor:
    """Lightweight sampler for one GPU. ``sample()`` is cheap (<1 ms) and thread-safe."""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._nv = _nvml()
        self._handle = None
        if self._nv is not None:
            try:
                self._handle = self._nv.nvmlDeviceGetHandleByIndex(index)
            except Exception:
                self._handle = None

    @property
    def available(self) -> bool:
        return self._handle is not None

    def sample(self) -> GPUSample | None:
        if self._handle is None:
            return None
        nv = self._nv
        try:
            util = nv.nvmlDeviceGetUtilizationRates(self._handle).gpu
            mem = nv.nvmlDeviceGetMemoryInfo(self._handle)
            try:
                temp = float(nv.nvmlDeviceGetTemperature(self._handle, nv.NVML_TEMPERATURE_GPU))
            except Exception:
                temp = None
            try:
                power = nv.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                plimit = nv.nvmlDeviceGetEnforcedPowerLimit(self._handle) / 1000.0
            except Exception:
                power = plimit = None
            proc_mem = None
            if "torch" in sys.modules:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    proc_mem = torch.cuda.memory_reserved(self.index) / 1024**2
            return GPUSample(time.time(), float(util), mem.used / 1024**2, mem.total / 1024**2, temp, power, plimit, proc_mem)
        except Exception as exc:
            log.debug("GPU sample failed: %s", exc)
            return None


def free_vram_mb(index: int = 0) -> float | None:
    """System-wide free VRAM (accounts for other applications)."""
    mon = GPUMonitor(index)
    s = mon.sample()
    if s is not None:
        return s.memory_free_mb
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info(index)
            return free / 1024**2
    except Exception:
        pass
    return None


def total_vram_mb(index: int = 0) -> float | None:
    s = GPUMonitor(index).sample()
    return s.memory_total_mb if s else None


def resolve_device(preference: str = "auto") -> str:
    """Map a user preference to a concrete torch device string, falling back to CPU safely."""
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            if pref.startswith("cuda"):
                idx = int(pref.split(":")[1]) if ":" in pref else 0
                return f"cuda:{idx}" if idx < torch.cuda.device_count() else "cuda:0"
            return "cuda:0"
    except Exception:
        pass
    if pref.startswith("cuda"):
        log.warning("CUDA requested but unavailable - falling back to CPU")
    return "cpu"


def cuda_cleanup() -> None:
    """Release cached GPU memory after a model is unloaded."""
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def is_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "out of memory" in text or "cuda error: out of memory" in text or "cudnn_status_alloc_failed" in text:
        return True
    try:
        import torch

        return isinstance(exc, torch.cuda.OutOfMemoryError)
    except Exception:
        return False


def run_compute_benchmark(device: str = "cuda:0", size: int = 4096, iters: int = 20) -> dict[str, float]:
    """Measure matmul throughput (TFLOPS) in FP32 / FP16 / BF16 - a quick sanity check of the GPU stack."""
    import torch

    out: dict[str, float] = {}
    dtypes = {"fp32": torch.float32}
    if device.startswith("cuda"):
        dtypes.update({"fp16": torch.float16, "bf16": torch.bfloat16})
    for name, dt in dtypes.items():
        try:
            a = torch.randn(size, size, device=device, dtype=dt)
            b = torch.randn(size, size, device=device, dtype=dt)
            for _ in range(3):
                a @ b
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                a @ b
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            out[name] = round(2 * size**3 * iters / dt_s / 1e12, 2)
            del a, b
        except Exception as exc:
            log.warning("compute benchmark %s failed: %s", name, exc)
    cuda_cleanup()
    return out


def configure_torch_threads() -> None:
    """Avoid CPU oversubscription when OpenCV, PyTorch and data loaders run side by side."""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if "torch" in sys.modules:
        import torch

        torch.set_num_threads(min(8, os.cpu_count() or 4))
