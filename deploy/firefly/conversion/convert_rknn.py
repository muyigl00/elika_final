#!/usr/bin/env python3
"""Compile a static custom YOLO26n-P2 ONNX graph to RK3576 INT8 RKNN."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import onnx
from rknn.api import RKNN


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def yolo26_outputs(path: Path) -> list[str]:
    graph = onnx.load(str(path), load_external_data=False)
    sigmoid: dict[int, str] = {}
    boxes: dict[int, str] = {}
    for node in graph.graph.node:
        match = re.fullmatch(r"/model\.(\d+)/Sigmoid", node.name)
        if match and node.output:
            sigmoid[int(match.group(1))] = node.output[0]
        match = re.fullmatch(r"/model\.(\d+)/Mul_2", node.name)
        if match and node.output:
            boxes[int(match.group(1))] = node.output[0]
    layers = sorted(set(sigmoid) & set(boxes))
    if not layers:
        raise RuntimeError("could not find YOLO26 Sigmoid/Mul_2 output pair")
    layer = layers[-1]
    return [sigmoid[layer], boxes[layer]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/calibration/dataset.txt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", default="rk3576")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    onnx_path, dataset = args.onnx.resolve(), args.dataset.resolve()
    if not onnx_path.is_file() or not dataset.is_file():
        raise FileNotFoundError(f"onnx={onnx_path} dataset={dataset}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    outputs = yolo26_outputs(onnx_path)
    calibration_count = sum(1 for line in dataset.read_text().splitlines() if line.strip())
    print(f"[RKNN_BUILD] target={args.target} outputs={outputs} calibration={calibration_count}", flush=True)
    rknn = RKNN(verbose=args.verbose)
    try:
        status = rknn.config(
            mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
            target_platform=args.target,
            # RKNN Toolkit2 2.5.0 crashes while matching this SDPA fusion on
            # the C2PSA attention block in the custom YOLO26n-P2 graph. The
            # toolkit explicitly recommends disabling only this rule.
            disable_rules=["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"],
        )
        if status != 0:
            raise RuntimeError(f"rknn.config failed: {status}")
        status = rknn.load_onnx(model=str(onnx_path), outputs=outputs)
        if status != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {status}")
        status = rknn.build(do_quantization=True, dataset=str(dataset))
        if status != 0:
            raise RuntimeError(f"rknn.build failed: {status}")
        status = rknn.export_rknn(str(args.output.resolve()))
        if status != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {status}")
    finally:
        rknn.release()
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": args.target,
        "precision": "INT8",
        "source_onnx": args.onnx.as_posix(),
        "source_sha256": digest(onnx_path),
        "rknn": args.output.as_posix(),
        "rknn_sha256": digest(args.output.resolve()),
        "output_nodes": outputs,
        "calibration_images": calibration_count,
        "normalization": {"mean": [0, 0, 0], "std": [255, 255, 255]},
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[RKNN_BUILD] complete output={args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
