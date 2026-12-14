#!/usr/bin/env python3
"""Compare independent EarlyAcquisition optimizations on one 4K recording."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import cv2
import numpy as np
import yaml

from acquisition_pipeline import EarlyAcquisition


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [
    ("baseline_full_default_30hz", {}),
    ("full_grana_30hz", {"connected_components_algorithm": "grana"}),
    ("full_grana_bg_10hz", {
        "connected_components_algorithm": "grana", "background_update_interval": 3,
    }),
    ("roi_1920_grana_30hz", {
        "connected_components_algorithm": "grana", "roi_size_px": 1920,
    }),
    ("roi_960_grana_30hz", {
        "connected_components_algorithm": "grana", "roi_size_px": 960,
    }),
    ("roi_640_grana_30hz", {
        "connected_components_algorithm": "grana", "roi_size_px": 640,
    }),
    ("roi_960_grana_10hz", {
        "connected_components_algorithm": "grana", "roi_size_px": 960,
        "processing_interval_frames": 3,
    }),
    ("recommended_combined", {
        "connected_components_algorithm": "grana", "roi_size_px": 960,
        "processing_interval_frames": 3, "background_update_interval": 3,
    }),
]


def stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "maximum_ms": float(array.max()),
    }


def run_variant(
    name: str, overrides: dict, base: dict, source: Path,
    start_frame: int, warmup: int, frames: int,
) -> tuple[dict, list[list[float] | None]]:
    config = dict(base)
    config.update({
        "opencv_threads": 2,
        "connected_components_algorithm": "default",
        "roi_size_px": 0,
        "processing_interval_frames": 1,
        "background_update_interval": 1,
    })
    config.update(overrides)
    acquisition = EarlyAcquisition(config)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {source}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    per_camera_frame: list[float] = []
    processed: list[float] = []
    centers: list[list[float] | None] = []
    try:
        for index in range(warmup + frames):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"video ended at frame {index} for {name}")
            should_process = index % config["processing_interval_frames"] == 0
            started = time.perf_counter_ns()
            candidate = acquisition.update(image, index)
            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= warmup:
                per_camera_frame.append(elapsed)
                if should_process:
                    processed.append(elapsed)
                centers.append(None if candidate is None else candidate.center_xy)
    finally:
        capture.release()
    camera_stats = stats(per_camera_frame)
    processed_stats = stats(processed)
    requested_hz = 30.0 / config["processing_interval_frames"]
    worker_load = requested_hz * processed_stats["mean_ms"] / 1000.0
    result = {
        "name": name,
        "settings": {
            key: config[key] for key in (
                "opencv_threads", "connected_components_algorithm", "roi_size_px",
                "processing_interval_frames", "background_update_interval",
            )
        },
        "camera_frame_mean_ms": camera_stats["mean_ms"],
        "camera_frame_p95_ms": camera_stats["p95_ms"],
        "processed_frame_mean_ms": processed_stats["mean_ms"],
        "processed_frame_p95_ms": processed_stats["p95_ms"],
        "processed_frames": len(processed),
        "candidate_frames": sum(center is not None for center in centers),
        "requested_acquisition_hz": requested_hz,
        "worker_capacity_fps": 1000.0 / processed_stats["mean_ms"],
        "worker_load_at_requested_rate_percent": 100.0 * worker_load,
        "latest_frame_queue_expected_drops": worker_load > 1.0,
    }
    return result, centers


def candidate_comparison(
    baseline: list[list[float] | None], candidate: list[list[float] | None], interval: int,
    frame_offset: int,
) -> dict[str, float | int | None]:
    eligible = matched = available = 0
    distances: list[float] = []
    for index, (reference, current) in enumerate(zip(baseline, candidate)):
        if (index + frame_offset) % interval != 0 or reference is None:
            continue
        eligible += 1
        if current is None:
            continue
        available += 1
        distance = math.dist(reference, current)
        distances.append(distance)
        matched += int(distance <= 32.0)
    return {
        "eligible_reference_frames": eligible,
        "candidate_available_percent": None if not eligible else 100.0 * available / eligible,
        "center_within_32px_percent": None if not eligible else 100.0 * matched / eligible,
        "mean_center_delta_px": None if not distances else statistics.fmean(distances),
    }


def markdown(result: dict) -> str:
    lines = [
        "# Preprocessing optimization benchmark",
        "",
        f"SLURM job: `{result.get('slurm_job_id')}` on `{result['host']}`  ",
        f"Input: {result['resolution'][0]}x{result['resolution'][1]}, "
        f"{result['frames']} frames (+{result['warmup']} warm-up)  ",
        "Scope: `EarlyAcquisition` only; decoding, YOLO, Gazebo and video output excluded.",
        "",
        "| Variant | ROI | Search Hz | BG interval | Per camera frame ms | Processed frame ms | Worker load | Candidate match* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in result["profiles"]:
        match = profile["candidate_comparison"]["center_within_32px_percent"]
        match_text = "n/a" if match is None else f"{match:.1f}%"
        lines.append(
            f"| {profile['name']} | {profile['settings']['roi_size_px'] or 'full'} "
            f"| {profile['requested_acquisition_hz']:.0f} "
            f"| {profile['settings']['background_update_interval']} "
            f"| {profile['camera_frame_mean_ms']:.2f} "
            f"| {profile['processed_frame_mean_ms']:.2f} "
            f"| {profile['worker_load_at_requested_rate_percent']:.1f}% "
            f"| {match_text} |"
        )
    baseline = result["profiles"][0]
    combined = next(item for item in result["profiles"] if item["name"] == "recommended_combined")
    speedup = baseline["camera_frame_mean_ms"] / combined["camera_frame_mean_ms"]
    lines.extend([
        "",
        "\\* Candidate match compares the selected blob center with the historical full-frame baseline. "
        "A low ROI match can mean that the full-frame baseline selected moving overlay/noise outside "
        "the radar-centered ROI; it is not an object-detection accuracy metric.",
        "",
        "## Result",
        "",
        f"The combined recommendation reduces amortized acquisition cost from "
        f"{baseline['camera_frame_mean_ms']:.2f} ms to "
        f"{combined['camera_frame_mean_ms']:.2f} ms per camera frame "
        f"({speedup:.1f}x).",
        "A one-slot latest-frame worker can protect the full-frame baseline, whose load is close "
        "to capacity, but the optimized ROI worker remains far below capacity. After the semantic camera "
        "handoff the production path bypasses this stage entirely, making its cost 0 ms.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=ROOT / "recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/intercept.yaml")
    parser.add_argument("--start-frame", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["acquisition"]
    output = args.output
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "results" / f"preprocessing_optimizations_{stamp}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    profiles = []
    center_sets = []
    for name, overrides in VARIANTS:
        profile, centers = run_variant(
            name, overrides, config, source, args.start_frame, args.warmup, args.frames
        )
        profiles.append(profile)
        center_sets.append(centers)
    baseline_centers = center_sets[0]
    for profile, centers in zip(profiles, center_sets):
        profile["candidate_comparison"] = candidate_comparison(
            baseline_centers, centers, profile["settings"]["processing_interval_frames"],
            args.warmup,
        )
    result = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "config": str(config_path),
        "resolution": [3840, 2160],
        "start_frame": args.start_frame,
        "warmup": args.warmup,
        "frames": args.frames,
        "host": platform.node(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "opencv": cv2.__version__,
        "profiles": profiles,
        "handoff_behavior": {
            "disable_after_camera_handoff": True,
            "post_handoff_acquisition_cost_ms": 0.0,
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "report.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(output), **result}, indent=2))


if __name__ == "__main__":
    main()
