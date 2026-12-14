#!/usr/bin/env python3
"""Build static TensorRT INT8 engines for the requested YOLO input sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import tensorrt as trt
from ultralytics import YOLO


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 960, 1920])
    parser.add_argument("--workspace-gb", type=float, default=8.0)
    parser.add_argument(
        "--reuse-existing", action="store_true",
        help="Validate and retain existing per-size engines instead of rebuilding them",
    )
    args = parser.parse_args()
    weights = args.weights.resolve()
    dataset = args.data.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not weights.is_file() or not dataset.is_file():
        raise FileNotFoundError(f"weights={weights} data={dataset}")

    records = []
    for size in args.sizes:
        if size < 320 or size % 32:
            raise ValueError(f"invalid input size: {size}")
        destination = output / f"shahed_yolo26n_p2_{size}_int8.engine"
        if args.reuse_existing and destination.is_file():
            loaded = YOLO(str(destination))
            names = {str(key): value for key, value in loaded.names.items()}
            record = {
                "input_size": size,
                "precision": "INT8 PTQ",
                "engine": str(destination),
                "bytes": destination.stat().st_size,
                "sha256": sha256(destination),
                "class_names": names,
                "reused": True,
            }
            records.append(record)
            print(
                f"[INT8_EXPORT] reuse size={size} bytes={record['bytes']} "
                f"sha256={record['sha256']}", flush=True,
            )
            continue
        print(
            f"[INT8_EXPORT] start size={size} TensorRT={trt.__version__} "
            f"destination={destination}", flush=True,
        )
        model = YOLO(str(weights))
        exported = Path(model.export(
            format="engine",
            imgsz=size,
            quantize=8,
            data=str(dataset),
            split="val",
            fraction=1.0,
            batch=1,
            dynamic=False,
            workspace=args.workspace_gb,
            device=0,
            verbose=False,
        )).resolve()
        if not exported.is_file():
            raise RuntimeError(f"Ultralytics returned missing engine: {exported}")
        if exported != destination:
            shutil.copy2(exported, destination)
        # Loading validates the Ultralytics metadata wrapper before simulations.
        loaded = YOLO(str(destination))
        names = {str(key): value for key, value in loaded.names.items()}
        record = {
            "input_size": size,
            "precision": "INT8 PTQ",
            "engine": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
            "class_names": names,
            "reused": False,
        }
        records.append(record)
        print(
            f"[INT8_EXPORT] complete size={size} bytes={record['bytes']} "
            f"sha256={record['sha256']}", flush=True,
        )

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "builder_host": "x86_64 NVIDIA GPU",
        "tensorrt_version": trt.__version__,
        "calibration_dataset": str(dataset),
        "weights": str(weights),
        "engines": records,
        "portability_warning": (
            "TensorRT engines are specific to the GPU architecture and TensorRT runtime; "
            "these L40S engines are not CAM-3576Q38/RKNN artifacts."
        ),
    }
    manifest_path = output / "int8_engine_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[INT8_EXPORT] manifest={manifest_path}")


if __name__ == "__main__":
    main()
