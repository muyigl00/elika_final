#!/usr/bin/env python3
"""Measure the exact image-only EarlyAcquisition stage at fixed thread counts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import time

import cv2
import numpy as np
import yaml

from acquisition_pipeline import EarlyAcquisition


ROOT = Path(__file__).resolve().parents[1]


def distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "maximum_ms": float(array.max()),
    }


def measure(
    source: Path,
    acquisition_config: dict,
    requested_threads: int,
    start_frame: int,
    warmup: int,
    frames: int,
) -> dict:
    config = dict(acquisition_config)
    config["opencv_threads"] = requested_threads
    # Keep this benchmark an isolated thread comparison of the historical
    # full-frame algorithm, independent of production ROI/rate settings.
    config["connected_components_algorithm"] = "default"
    config["roi_size_px"] = 0
    config["processing_interval_frames"] = 1
    config["background_update_interval"] = 1
    acquisition = EarlyAcquisition(config)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {source}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    timings: list[float] = []
    cpu_timings: list[float] = []
    candidates = 0
    width = height = 0
    try:
        for index in range(warmup + frames):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"video ended at measured frame {index}")
            height, width = image.shape[:2]
            cpu_before = resource.getrusage(resource.RUSAGE_SELF)
            cpu_start = cpu_before.ru_utime + cpu_before.ru_stime
            started = time.perf_counter_ns()
            candidate = acquisition.update(image, index)
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            cpu_after = resource.getrusage(resource.RUSAGE_SELF)
            cpu_end = cpu_after.ru_utime + cpu_after.ru_stime
            if index >= warmup:
                timings.append(elapsed_ms)
                cpu_timings.append((cpu_end - cpu_start) * 1000.0)
                candidates += int(candidate is not None)
    finally:
        capture.release()
    latency = distribution(timings)
    mean_cpu_ms = statistics.fmean(cpu_timings)
    return {
        "requested_threads": requested_threads,
        "effective_threads": acquisition.effective_opencv_threads,
        "resolution": [width, height],
        "measured_frames": frames,
        **latency,
        "stage_fps": 1000.0 / latency["mean_ms"],
        "mean_cpu_ms_per_frame": mean_cpu_ms,
        "mean_cpu_cores_used": mean_cpu_ms / latency["mean_ms"],
        "candidate_frames": candidates,
    }


def markdown(result: dict) -> str:
    lines = [
        "# OpenCV preprocessing thread benchmark",
        "",
        f"Source: `{result['source']}`  ",
        f"Resolution: {result['resolution'][0]}x{result['resolution'][1]}  ",
        f"Frames per setting: {result['frames']} (+{result['warmup']} warm-up)  ",
        "",
        "`0` means OpenCV internal parallelism disabled and is effectively one thread.",
        "Decode, YOLO, Gazebo and video writing are deliberately excluded.",
        "",
        "| Requested | Effective | Mean ms | p95 ms | Stage FPS | CPU cores used |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in result["profiles"]:
        lines.append(
            f"| {profile['requested_threads']} | {profile['effective_threads']} "
            f"| {profile['mean_ms']:.2f} | {profile['p95_ms']:.2f} "
            f"| {profile['stage_fps']:.1f} | {profile['mean_cpu_cores_used']:.2f} |"
        )
    best = min(result["profiles"], key=lambda item: item["mean_ms"])
    zero = next(item for item in result["profiles"] if item["requested_threads"] == 0)
    configured = next(
        item for item in result["profiles"]
        if item["requested_threads"] == result["configured_default_threads"]
    )
    if configured["mean_ms"] < zero["mean_ms"]:
        comparison = (
            f"The configured {configured['requested_threads']}-thread default reduces this "
            f"stage from {zero['mean_ms']:.2f} ms to {configured['mean_ms']:.2f} ms "
            f"({zero['mean_ms'] / configured['mean_ms']:.2f}x faster)."
        )
    else:
        comparison = (
            f"The configured default measured {configured['mean_ms']:.2f} ms versus "
            f"{zero['mean_ms']:.2f} ms at zero; this indicates CPU contention or "
            "insufficiently reserved cores and must not be treated as a scaling result."
        )
    lines.extend([
        "",
        "## Conclusion",
        "",
        comparison,
        f"The fastest measured setting is {best['requested_threads']} requested threads, "
        f"and the configured default is {result['configured_default_threads']}. "
        "Thread scaling is platform-specific and should be repeated on deployment hardware.",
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
    parser.add_argument("--threads", default="0,1,2,4,8")
    parser.add_argument("--start-frame", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    requested = [int(value) for value in args.threads.split(",")]
    if any(value < 0 for value in requested) or len(set(requested)) != len(requested):
        raise ValueError("--threads must contain unique non-negative integers")
    configured_default = int(config["acquisition"].get("opencv_threads", 2))
    if 0 not in requested or configured_default not in requested:
        raise ValueError("--threads must include 0 and the configured default")
    if args.frames < 1 or args.warmup < 1:
        raise ValueError("--frames and --warmup must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or ROOT / "results" / f"preprocessing_threads_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    profiles = [
        measure(source, config["acquisition"], threads, args.start_frame,
                args.warmup, args.frames)
        for threads in requested
    ]
    result = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "config": str(config_path),
        "resolution": profiles[0]["resolution"],
        "start_frame": args.start_frame,
        "warmup": args.warmup,
        "frames": args.frames,
        "configured_default_threads": configured_default,
        "host": platform.node(),
        "cpu": platform.processor() or "unknown",
        "logical_cpus_visible": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "opencv": cv2.__version__,
        "scope": "EarlyAcquisition only; video decode excluded",
        "profiles": profiles,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "report.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(output), **result}, indent=2))


if __name__ == "__main__":
    main()
