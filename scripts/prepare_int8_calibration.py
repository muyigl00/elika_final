#!/usr/bin/env python3
"""Create a deterministic, unlabeled TensorRT INT8 calibration image set."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml


def evenly_spaced_indices(frame_count: int, count: int) -> list[int]:
    if frame_count < 1 or count < 1:
        return []
    if count == 1:
        return [frame_count // 2]
    return sorted({round(i * (frame_count - 1) / (count - 1)) for i in range(count)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=int, default=240)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    if args.images < len(args.videos):
        raise ValueError("--images must be at least the number of videos")

    output = args.output.resolve()
    image_dir = output / "images" / "calibration"
    image_dir.mkdir(parents=True, exist_ok=True)
    for stale in image_dir.glob("*.jpg"):
        stale.unlink()

    base = args.images // len(args.videos)
    remainder = args.images % len(args.videos)
    written = 0
    source_summary = []
    for video_index, source in enumerate(args.videos):
        source = source.resolve()
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open calibration video: {source}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        requested = base + (1 if video_index < remainder else 0)
        selected = evenly_spaced_indices(frame_count, requested)
        source_written = 0
        for frame_index in selected:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"cannot read frame {frame_index} from {source}")
            destination = image_dir / f"v{video_index:02d}_f{frame_index:06d}.jpg"
            if not cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"cannot write calibration image: {destination}")
            written += 1
            source_written += 1
        capture.release()
        source_summary.append((source, frame_count, source_written))

    dataset = {
        "path": str(output),
        "train": "images/calibration",
        "val": "images/calibration",
        "names": {0: "bird", 1: "not", 2: "shahed"},
    }
    dataset_path = output / "dataset.yaml"
    dataset_path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    print(f"[INT8_CALIBRATION] images={written} dataset={dataset_path}")
    for source, frame_count, source_written in source_summary:
        print(
            f"[INT8_CALIBRATION] source={source} frames={frame_count} "
            f"samples={source_written}"
        )


if __name__ == "__main__":
    main()
