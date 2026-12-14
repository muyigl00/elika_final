#!/usr/bin/env python3
"""Export the local Shahed nano/P2 checkpoint to a static, neutral ONNX model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_shape(value_info) -> list[int | str | None]:
    dimensions = value_info.type.tensor_type.shape.dim
    return [
        dimension.dim_value
        if dimension.HasField("dim_value")
        else dimension.dim_param or None
        for dimension in dimensions
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/detector/shahed_full_best.pt")
    parser.add_argument(
        "--output", default="models/deployment/shahed_yolo26n_p2_640.onnx"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    if args.imgsz < 320 or args.imgsz % 32:
        raise ValueError("--imgsz must be >=320 and divisible by 32")
    source = project_path(args.model)
    output = project_path(args.output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.suffix != ".onnx":
        raise ValueError("--output must end in .onnx")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Never let Ultralytics mutate this locked environment during export.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import onnx
    import torch
    from ultralytics import YOLO

    if args.device.casefold() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU export requested but torch.cuda.is_available() is false")

    detector = YOLO(str(source))
    if 4 not in detector.model.stride.tolist():
        raise RuntimeError("Expected the Shahed P2/4 checkpoint")
    exported = Path(
        detector.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=False,
            dynamic=False,
            batch=1,
            nms=False,
            device=args.device,
        )
    ).resolve()
    if not exported.is_file():
        raise RuntimeError(f"Ultralytics did not create the expected ONNX file: {exported}")
    if exported != output:
        os.replace(exported, output)

    graph = onnx.load(str(output), load_external_data=True)
    onnx.checker.check_model(graph)
    metadata = {
        "format": "ONNX",
        "source_model": str(source.relative_to(ROOT)),
        "source_sha256": sha256(source),
        "onnx_model": str(output.relative_to(ROOT)),
        "onnx_sha256": sha256(output),
        "opset": args.opset,
        "batch": 1,
        "input_size": [args.imgsz, args.imgsz],
        "input_dtype": "float32",
        "dynamic_shapes": False,
        "embedded_nms": False,
        "classes": {str(key): value for key, value in detector.names.items()},
        "strides": [float(value) for value in detector.model.stride.tolist()],
        "inputs": {value.name: tensor_shape(value) for value in graph.graph.input},
        "outputs": {value.name: tensor_shape(value) for value in graph.graph.output},
        "deployment": {
            "target": "NVIDIA Jetson Orin Nano Super 8 GB",
            "recommended_backend": "TensorRT",
            "recommended_precision": "FP16",
            "engine_build_location": "target Jetson",
        },
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[ONNX_EXPORT pid={os.getpid()}] model={output}")
    print(f"[ONNX_EXPORT pid={os.getpid()}] metadata={metadata_path}")
    print(f"[ONNX_EXPORT pid={os.getpid()}] sha256={metadata['onnx_sha256']}")


if __name__ == "__main__":
    main()
