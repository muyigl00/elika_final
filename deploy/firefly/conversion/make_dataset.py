#!/usr/bin/env python3
"""Create the absolute-path calibration list required by RKNN Toolkit2."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("data/calibration/images"))
    parser.add_argument("--output", type=Path, default=Path("data/calibration/dataset.txt"))
    args = parser.parse_args()
    images = sorted(p.resolve() for p in args.images.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) < 100:
        raise RuntimeError(f"at least 100 calibration images required, found {len(images)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(map(str, images)) + "\n", encoding="utf-8")
    print(f"[DATASET] images={len(images)} output={args.output.resolve()}")


if __name__ == "__main__":
    main()
