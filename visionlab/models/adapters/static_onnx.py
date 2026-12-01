"""The CUDA graph path for VisionLab's fixed 1080p detector export."""
from __future__ import annotations

from threading import current_thread

import cv2
import numpy as np

from visionlab.models.base import Detections


class StaticONNXDetector:
    def __init__(self, weights: str, device: str, names: list[str], input_width: int = 1152) -> None:
        import onnxruntime as ort
        import torch

        self.thread = current_thread()
        self.names = names
        self.resized_size = input_width, round(1080 * input_width / 1920)
        input_height = (self.resized_size[1] + 31) // 32 * 32
        self.input_size = input_height, input_width
        top_pad = (input_height - self.resized_size[1]) // 2
        self._image_rows = slice(top_pad, top_pad + self.resized_size[1])
        self.stream = torch.cuda.Stream(device=device)
        device_id = self.stream.device_index
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        options = {
            "device_id": device_id,
            "user_compute_stream": str(self.stream.cuda_stream),
            "enable_cuda_graph": "1",
        }
        self.session = ort.InferenceSession(weights, session_options, providers=[("CUDAExecutionProvider", options)])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime selected a provider other than CUDA")
        input_spec, = self.session.get_inputs()
        output_spec, = self.session.get_outputs()
        if (input_spec.shape != [1, 3, *self.input_size] or len(output_spec.shape) != 3
                or output_spec.shape[:2] != [1, 4 + len(names)] or not isinstance(output_spec.shape[2], int)
                or input_spec.type != "tensor(float16)" or output_spec.type != "tensor(float16)"):
            raise ValueError("Export tensors do not match the fixed 1080p FP16 detector")

        self._host = torch.full((*self.input_size, 3), 114, dtype=torch.uint8, pin_memory=True)
        self._host_image = self._host.numpy()
        self._pixels = torch.empty_like(self._host, device=device)
        self._input = torch.empty(input_spec.shape, dtype=torch.float16, device=device)
        self._output = torch.empty(output_spec.shape, dtype=torch.float16, device=device)
        self._host_output = torch.empty(output_spec.shape, dtype=torch.float16, pin_memory=True)
        self.binding = self.session.io_binding()
        self.binding.bind_input(input_spec.name, "cuda", device_id, np.float16,
                                tuple(self._input.shape), self._input.data_ptr())
        self.binding.bind_output(output_spec.name, "cuda", device_id, np.float16,
                                 tuple(self._output.shape), self._output.data_ptr())
        self.run_options = ort.RunOptions()
        self.run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def predict(self, image: np.ndarray, conf: float, iou: float) -> Detections:
        import torch
        from ultralytics.utils import nms, ops

        cv2.resize(image, self.resized_size, dst=self._host_image[self._image_rows], interpolation=cv2.INTER_LINEAR)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            try:
                self._pixels.copy_(self._host, non_blocking=True)
                self._input[0].copy_(self._pixels.flip(-1).permute(2, 0, 1))
                self._input.div_(255)
                self.session.run_with_iobinding(self.binding, self.run_options)
                self._host_output.copy_(self._output, non_blocking=True)
            finally:
                self.stream.synchronize()
        rows = nms.non_max_suppression(self._host_output, conf, iou, max_det=300)[0]
        if not len(rows):
            return Detections.empty()
        rows[:, :4] = ops.scale_boxes(self.input_size, rows[:, :4], image.shape)
        boxes = rows.numpy()
        return Detections.from_arrays(boxes[:, :4], boxes[:, 4], boxes[:, 5], self.names)
