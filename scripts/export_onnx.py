"""Export trained models to ONNX.

Usage:
    python scripts/export_onnx.py detector WEIGHTS_PT [IMGSZ]
    python scripts/export_onnx.py reid CHECKPOINT ARCH NUM_TRAIN_IDS OUT_ONNX

Detector export uses Ultralytics (AGPL-3.0) and writes the .onnx file next to the weights.
Re-ID export loads a torchreid checkpoint, exports a dynamic batch graph and checks that
ONNX Runtime reproduces the PyTorch features. Not executed in the generation sandbox
(no torch there); the parity check is built in so you can verify it on your machine.
"""
import sys


def export_detector(weights: str, imgsz: int) -> None:
    from ultralytics import YOLO

    path = YOLO(weights).export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)
    print("Exported:", path)


def export_reid(ckpt: str, arch: str, num_ids: int, out: str) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    import torchreid

    model = torchreid.models.build_model(name=arch, num_classes=num_ids, loss="softmax", pretrained=False)
    torchreid.utils.load_pretrained_weights(model, ckpt)
    model.eval()
    dummy = torch.randn(2, 3, 256, 128)
    torch.onnx.export(
        model, dummy, out, input_names=["input"], output_names=["features"],
        dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}}, opset_version=13,
    )
    with torch.no_grad():
        ref = model(dummy).numpy()
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": dummy.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"Exported {out}. Max abs difference PyTorch vs ONNX Runtime: {err:.2e}")
    if err > 1e-3:
        sys.exit("Parity check failed, do not use this export.")


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "detector":
        export_detector(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1280)
    elif sys.argv[1] == "reid" and len(sys.argv) >= 6:
        export_reid(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
