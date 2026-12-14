#!/usr/bin/env python3
"""Export static YOLO26n-P2 ONNX graphs without embedded NMS."""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 960])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        if size < 320 or size % 32:
            raise ValueError(f"invalid size: {size}")
        model = YOLO(str(args.weights.resolve()))
        exported = Path(model.export(
            format="onnx", imgsz=size, opset=17, simplify=False,
            dynamic=False, batch=1, nms=False, device=args.device,
        )).resolve()
        destination = args.output_dir.resolve() / f"shahed_yolo26n_p2_{size}.onnx"
        exported.replace(destination)
        print(f"[ONNX_EXPORT] size={size} output={destination}", flush=True)


if __name__ == "__main__":
    main()
