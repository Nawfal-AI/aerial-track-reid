"""Post training INT8 quantization to a QDQ ONNX model, ready for TensorRT or ONNX Runtime.

TensorRT honours the QuantizeLinear and DequantizeLinear nodes (explicit quantization), so the
resulting model can go straight into trtexec with the int8 option and no calibration cache.
Calibration images must come from data that is NOT used for the accuracy evaluation.
Detection heads are often sensitive to INT8: use exclude_patterns to keep selected nodes in FP32
and measure the effect, instead of assuming.
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

from .preprocess import preprocess

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def list_images(folder: str) -> List[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def check_disjoint(calib: Sequence[str], evaluation: Sequence[str]) -> None:
    overlap = {os.path.basename(p) for p in calib} & {os.path.basename(p) for p in evaluation}
    if overlap:
        raise ValueError(f"{len(overlap)} calibration images are also evaluation images, for example {sorted(overlap)[:3]}. "
                         "Calibrating on the evaluation set inflates INT8 accuracy.")


class _Reader:
    def __init__(self, paths: Sequence[str], input_name: str, size: int):
        self.paths, self.name, self.size = list(paths), input_name, size
        self._it: Optional[Iterator[str]] = iter(self.paths)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        import cv2

        for p in self._it:  # type: ignore[union-attr]
            img = cv2.imread(p)
            if img is None:
                continue
            return {self.name: preprocess(img, self.size)[0]}
        return None

    def rewind(self) -> None:
        self._it = iter(self.paths)


def quantize_int8(
    model_in: str, model_out: str, calib_images: Sequence[str], size: int,
    method: str = "entropy", exclude_patterns: Sequence[str] = (), per_channel: bool = True,
) -> Dict[str, object]:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    model = onnx.load(model_in)
    input_name = model.graph.input[0].name
    exclude = [n.name for n in model.graph.node if any(re.search(p, n.name) for p in exclude_patterns)]

    class Reader(_Reader, CalibrationDataReader):  # type: ignore[misc]
        pass

    reader = Reader(calib_images, input_name, size)
    methods = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}
    quantize_static(
        model_in, model_out, reader,
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=per_channel, calibrate_method=methods[method], nodes_to_exclude=exclude,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    q = onnx.load(model_out)
    n_q = sum(1 for n in q.graph.node if n.op_type == "QuantizeLinear")
    return {"model": model_out, "calibration_images": len(calib_images), "method": method,
            "excluded_nodes": len(exclude), "quantize_nodes": n_q, "size_mb": os.path.getsize(model_out) / 1e6}
