#!/usr/bin/env python3
"""Benchmark the onboard perception/tracking path from recorded camera frames.

Gazebo is deliberately not started.  A recorded 4K camera stream is only the
repeatable input stimulus.  Timings cover decode, image-only acquisition, ROI,
YOLO, tracking/Kalman, guidance math and telemetry logging.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from acquisition_pipeline import (
    ClassificationTracker,
    ConstantVelocityKalman2D,
    ConstantVelocityKalman3D,
    EarlyAcquisition,
    crop_box_roi,
    crop_candidate_roi,
    translate_box,
)


ROOT = Path(__file__).resolve().parents[1]
FRAME_PERIOD_S = 1.0 / 30.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], level: float) -> float | None:
    return None if not values else float(np.percentile(values, level))


def stats_ms(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None,
                "p95_ms": None, "p99_ms": None, "maximum_ms": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
        "maximum_ms": float(array.max()),
    }


def distribution(values: list[float], suffix: str = "") -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, f"mean{suffix}": None, f"p50{suffix}": None,
                f"p95{suffix}": None, f"maximum{suffix}": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        f"mean{suffix}": float(array.mean()),
        f"p50{suffix}": float(np.median(array)),
        f"p95{suffix}": float(np.percentile(array, 95)),
        f"maximum{suffix}": float(array.max()),
    }


@contextmanager
def timed(stage: dict[str, list[float]], name: str):
    started = time.perf_counter_ns()
    try:
        yield
    finally:
        stage[name].append((time.perf_counter_ns() - started) / 1e6)


class LoopingVideo:
    def __init__(self, path: Path, start_frame: int) -> None:
        self.path = path
        self.start_frame = start_frame
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    def read(self) -> np.ndarray:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"cannot decode frame from {self.path}")
        return frame

    def close(self) -> None:
        self.capture.release()


class NvidiaSampler:
    FIELDS = (
        "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,"
        "clocks.current.sm"
    )

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples: list[list[float]] = []
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: str | None = None

    def _run(self) -> None:
        visible_device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0]
        while not self.stop_event.is_set():
            try:
                completed = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={self.FIELDS}",
                     "--format=csv,noheader,nounits", f"--id={visible_device}"],
                    check=True, capture_output=True, text=True, timeout=2.0,
                )
                line = completed.stdout.strip().splitlines()[0]
                self.samples.append([float(part.strip()) for part in line.split(",")])
            except Exception as error:  # resource telemetry must not abort inference
                self.error = str(error)
            self.stop_event.wait(self.interval_s)

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)

    def summary(self) -> dict[str, Any]:
        columns = list(zip(*self.samples)) if self.samples else [[]] * 6
        return {
            "sample_interval_s": self.interval_s,
            "error": self.error,
            "gpu_utilization": distribution(list(columns[0]), "_percent"),
            "vram_used": distribution(list(columns[1]), "_mib"),
            "vram_total_mib": None if not self.samples else self.samples[0][2],
            "power_draw": distribution(list(columns[3]), "_w"),
            "temperature": distribution(list(columns[4]), "_c"),
            "sm_clock": distribution(list(columns[5]), "_mhz"),
        }


class UnsupportedAcceleratorSampler:
    """Keep the result schema stable when nvidia-smi is unavailable."""

    def __init__(self, device: str) -> None:
        self.device = device

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def summary(self) -> dict[str, Any]:
        empty_percent = distribution([], "_percent")
        empty_mib = distribution([], "_mib")
        return {
            "sample_interval_s": None,
            "error": f"nvidia-smi telemetry is unavailable for device={self.device}",
            "gpu_utilization": empty_percent,
            "vram_used": empty_mib,
            "vram_total_mib": None,
            "power_draw": distribution([], "_w"),
            "temperature": distribution([], "_c"),
            "sm_clock": distribution([], "_mhz"),
        }


def resolve_device(requested: str) -> str:
    value = requested.casefold()
    if value != "auto":
        return value
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_cuda_device(device: str) -> bool:
    return device == "cuda" or device.startswith("cuda:") or device.isdigit()


def synchronize_accelerator(device: str) -> None:
    if is_cuda_device(device):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: str) -> None:
    if is_cuda_device(device):
        torch.cuda.reset_peak_memory_stats()


def accelerator_memory(device: str) -> dict[str, float | None]:
    if is_cuda_device(device):
        return {
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }
    if device == "mps":
        return {
            "torch_peak_allocated_mib": torch.mps.current_allocated_memory() / (1024 ** 2),
            "torch_peak_reserved_mib": torch.mps.driver_allocated_memory() / (1024 ** 2),
        }
    return {"torch_peak_allocated_mib": None, "torch_peak_reserved_mib": None}


def peak_rss_mib(usage: resource.struct_rusage) -> float:
    # Linux reports KiB, while macOS reports bytes.
    divisor = 1024.0 ** 2 if platform.system() == "Darwin" else 1024.0
    return usage.ru_maxrss / divisor


def center_roi(frame: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = frame.shape[:2]
    size = min(size, height, width)
    x0, y0 = (width - size) // 2, (height - size) // 2
    return np.ascontiguousarray(frame[y0:y0 + size, x0:x0 + size]), (x0, y0)


def best_shahed_box(result, origin: tuple[int, int]) -> tuple[list[float] | None, float | None]:
    if result.boxes is None or len(result.boxes) == 0:
        return None, None
    boxes = result.boxes
    matches = torch.nonzero(boxes.cls == 2, as_tuple=False).flatten()
    if matches.numel() == 0:
        return None, None
    confidences = boxes.conf[matches]
    index = int(matches[int(torch.argmax(confidences))].item())
    local = [float(value) for value in boxes.xyxy[index].detach().cpu().tolist()]
    return translate_box(local, origin), float(boxes.conf[index].item())


def guidance_update(
    image_filter: ConstantVelocityKalman2D,
    world_filter: ConstantVelocityKalman3D,
    box: list[float] | None,
    width: int,
    height: int,
    dt_s: float,
) -> dict[str, float]:
    if not image_filter.initialized:
        image_filter.initialize((width / 2.0, height / 2.0), position_std_m=100.0)
    else:
        image_filter.predict(dt_s)
    if box is not None:
        center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        image_filter.update(center, noise_std_m=4.0)
    image_filter.limit_velocity(250.0)
    state = image_filter.state
    # A unit-depth bearing update exercises the real 3-D filter/matrix path.
    bearing = np.array([
        1.0,
        (float(state[0]) - width / 2.0) / max(1.0, width),
        -(float(state[1]) - height / 2.0) / max(1.0, height),
    ])
    bearing /= np.linalg.norm(bearing)
    measurement = bearing * 1000.0
    if not world_filter.initialized:
        world_filter.initialize(measurement.tolist(), position_std_m=100.0)
    else:
        world_filter.predict(dt_s)
        world_filter.update(measurement.tolist(), noise_std_m=25.0)
    los_rate_x = float(state[2]) / max(1.0, width)
    los_rate_y = float(state[3]) / max(1.0, height)
    return {
        "yaw_rate_command": 3.0 * los_rate_x,
        "pitch_rate_command": -3.0 * los_rate_y,
        "track_error_x": (float(state[0]) - width / 2.0) / width,
        "track_error_y": (float(state[1]) - height / 2.0) / height,
    }


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run_profile(
    *, model: YOLO, source_path: Path, output_dir: Path, config: dict[str, Any],
    name: str, imgsz: int, inference_hz: float, iterations: int, warmup: int,
    start_frame: int, paced: bool, device: str, engine_backend: bool,
) -> dict[str, Any]:
    source = LoopingVideo(source_path, start_frame)
    acquisition = EarlyAcquisition(config["acquisition"])
    tracker = ClassificationTracker(config["classification"], config["tracking"])
    image_filter = ConstantVelocityKalman2D(acceleration_std_mps2=20.0)
    world_filter = ConstantVelocityKalman3D(acceleration_std_mps2=20.0)
    stage: dict[str, list[float]] = defaultdict(list)
    confidences: list[float] = []
    detected_frames = 0
    inference_frames = 0
    deadline_misses = 0
    frame_latencies: list[float] = []
    inference_stride = max(1, round(30.0 / inference_hz))
    log_path = output_dir / f"{name}_{'realtime' if paced else 'throughput'}.jsonl"
    process_before = resource.getrusage(resource.RUSAGE_SELF)
    cpu_before = process_before.ru_utime + process_before.ru_stime
    wall_started = time.perf_counter()
    reset_peak_memory(device)
    measured_started: float | None = None
    measured_cpu_started: float | None = None
    with log_path.open("w", encoding="utf-8", buffering=1024 * 1024) as log_stream:
        sampler = NvidiaSampler() if is_cuda_device(device) else UnsupportedAcceleratorSampler(device)
        with sampler as gpu_sampler:
            try:
                total = warmup + iterations
                for loop_index in range(total):
                    scheduled = time.perf_counter()
                    frame_stage: dict[str, list[float]] = defaultdict(list)
                    with timed(frame_stage, "decode"):
                        frame = source.read()
                    with timed(frame_stage, "early_acquisition"):
                        candidate = acquisition.update(frame, loop_index)
                    with timed(frame_stage, "roi"):
                        if tracker.center is not None:
                            predicted_box = [
                                tracker.center[0] - imgsz / 2,
                                tracker.center[1] - imgsz / 2,
                                tracker.center[0] + imgsz / 2,
                                tracker.center[1] + imgsz / 2,
                            ]
                            roi, origin = crop_box_roi(frame, predicted_box, imgsz)
                            roi = np.ascontiguousarray(roi)
                        elif candidate is not None:
                            roi_view, origin = crop_candidate_roi(frame, candidate, imgsz)
                            roi = np.ascontiguousarray(roi_view)
                        else:
                            roi, origin = center_roi(frame, imgsz)
                    box, confidence = None, None
                    should_infer = loop_index % inference_stride == 0
                    if should_infer:
                        synchronize_accelerator(device)
                        with timed(frame_stage, "yolo_wall"):
                            predict_options = dict(
                                source=roi, imgsz=imgsz, conf=0.20, iou=0.45,
                                classes=[2], device=device, verbose=False,
                            )
                            if device != "cpu" and not engine_backend:
                                predict_options["quantize"] = "fp16"
                            result = model.predict(**predict_options)[0]
                            synchronize_accelerator(device)
                        with timed(frame_stage, "box_extract"):
                            box, confidence = best_shahed_box(result, origin)
                        if loop_index >= warmup:
                            inference_frames += 1
                            stage["yolo_preprocess"].append(float(result.speed["preprocess"]))
                            stage["yolo_inference"].append(float(result.speed["inference"]))
                            stage["yolo_postprocess"].append(float(result.speed["postprocess"]))
                    with timed(frame_stage, "tracking"):
                        track = tracker.update(candidate, box)
                    with timed(frame_stage, "kalman_guidance"):
                        command = guidance_update(
                            image_filter, world_filter, box, frame.shape[1],
                            frame.shape[0], FRAME_PERIOD_S,
                        )
                    with timed(frame_stage, "telemetry_logging"):
                        log_stream.write(json.dumps({
                            "frame": loop_index,
                            "detection": box is not None,
                            "confidence": confidence,
                            "track_active": track["track_active"],
                            "track_stable": track["track_stable"],
                            "command": command,
                        }, separators=(",", ":")) + "\n")
                    frame_ms = sum(values[0] for values in frame_stage.values())
                    if loop_index == warmup:
                        gpu_sampler.samples.clear()
                        reset_peak_memory(device)
                        measured_started = time.perf_counter()
                        usage = resource.getrusage(resource.RUSAGE_SELF)
                        measured_cpu_started = usage.ru_utime + usage.ru_stime
                    if loop_index >= warmup:
                        for key, values in frame_stage.items():
                            stage[key].extend(values)
                        frame_latencies.append(frame_ms)
                        if box is not None:
                            detected_frames += 1
                            if confidence is not None:
                                confidences.append(confidence)
                        if frame_ms > 1000.0 * FRAME_PERIOD_S:
                            deadline_misses += 1
                    if paced:
                        remaining = FRAME_PERIOD_S - (time.perf_counter() - scheduled)
                        if remaining > 0.0:
                            time.sleep(remaining)
            finally:
                source.close()
    wall_finished = time.perf_counter()
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_after = usage_after.ru_utime + usage_after.ru_stime
    measured_wall_s = wall_finished - (measured_started or wall_started)
    measured_cpu_s = cpu_after - (measured_cpu_started if measured_cpu_started is not None else cpu_before)
    process_cpu_percent_one_core = 100.0 * measured_cpu_s / max(1e-9, measured_wall_s)
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    mean_latency = statistics.fmean(frame_latencies)
    memory = accelerator_memory(device)
    return {
        "profile": name,
        "mode": "realtime_30fps" if paced else "maximum_throughput",
        "imgsz": imgsz,
        "roi_size_px": imgsz,
        "camera_fps": 30.0,
        "yolo_requested_hz": inference_hz,
        "yolo_stride_frames": inference_stride,
        "warmup_frames_excluded": warmup,
        "measured_camera_frames": iterations,
        "measured_inference_frames": inference_frames,
        "wall_duration_s": measured_wall_s,
        "achieved_camera_pipeline_fps": iterations / measured_wall_s,
        "achieved_yolo_result_fps": inference_frames / measured_wall_s,
        "deadline_30fps_ms": 1000.0 / 30.0,
        "deadline_miss_frames": deadline_misses,
        "deadline_miss_percent": 100.0 * deadline_misses / iterations,
        "frame_to_result": stats_ms(frame_latencies),
        "stages": {key: stats_ms(values) for key, values in sorted(stage.items())},
        "detections": {
            "frames": detected_frames,
            "percent_of_inference_frames": 100.0 * detected_frames / max(1, inference_frames),
            "confidence_mean": None if not confidences else statistics.fmean(confidences),
            "confidence_p50": percentile(confidences, 50),
        },
        "cpu": {
            "process_cpu_percent_one_core_basis": process_cpu_percent_one_core,
            "allocated_logical_cpus": allocated_cpus,
            "percent_of_allocation": process_cpu_percent_one_core / allocated_cpus,
            "cpu_seconds": measured_cpu_s,
        },
        "memory": {
            "process_peak_rss_mib_cumulative": peak_rss_mib(usage_after),
            **memory,
        },
        "gpu": gpu_sampler.summary(),
        "telemetry_log_bytes": log_path.stat().st_size,
        "mean_compute_margin_to_30fps_ms": 1000.0 / 30.0 - mean_latency,
    }


def markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# Onboard pipeline performance report (no simulation)", "",
        f"- UTC: {result['created_utc']}",
        f"- Host/GPU: {result['system']['hostname']} / {result['system']['gpu_name']}",
        f"- CPU: {result['system']['cpu_model']}",
        f"- Model: {result['model']['architecture']}, {result['model']['parameters']:,} parameters",
        f"- Input recording: `{result['source']['path']}` ({result['source']['width']}x{result['source']['height']} @ {result['source']['fps']:.1f} FPS)",
        "",
        "Gazebo, rendering and flight physics were not started. The recording is a deterministic camera stimulus; MP4 decode is included, but physical sensor exposure/driver latency is not.",
        "",
        "| Profile | Mode | YOLO Hz | Pipeline FPS | Frame mean/p95 | YOLO inference mean/p95 | CPU (1-core basis) | GPU mean/p95 | VRAM peak | RSS peak* | 30-FPS misses | Detection hits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in result["profiles"]:
        inference = profile["stages"].get("yolo_inference", {})
        gpu = profile["gpu"]["gpu_utilization"]
        vram = profile["gpu"]["vram_used"]
        lines.append(
            f"| {profile['profile']} | {profile['mode']} | {profile['yolo_requested_hz']:.0f} | "
            f"{profile['achieved_camera_pipeline_fps']:.1f} | "
            f"{profile['frame_to_result']['mean_ms']:.2f}/{profile['frame_to_result']['p95_ms']:.2f} ms | "
            f"{(inference.get('mean_ms') or 0):.2f}/{(inference.get('p95_ms') or 0):.2f} ms | "
            f"{profile['cpu']['process_cpu_percent_one_core_basis']:.1f}% | "
            f"{(gpu.get('mean_percent') or 0):.1f}/{(gpu.get('p95_percent') or 0):.1f}% | "
            f"{(vram.get('maximum_mib') or 0):.0f} MiB | "
            f"{profile['memory']['process_peak_rss_mib_cumulative']:.0f} MiB | "
            f"{profile['deadline_miss_percent']:.1f}% | "
            f"{profile['detections']['frames']}/{profile['measured_inference_frames']} |"
        )
    lines += [
        "", "*RSS is the process high-water mark and therefore cumulative across profiles; per-profile CUDA peaks are reset.*",
        "", "## What is measured", "",
        "- 4K MP4 decode (a reproducible substitute for the camera input)",
        "- full-frame image-only early acquisition", "- native-pixel ROI selection/copy",
        "- YOLO FP16 preprocessing, GPU inference and postprocessing",
        "- classification evidence, image tracking, 2-D and 3-D Kalman updates",
        "- proportional-navigation-style guidance math and buffered JSON telemetry",
        "", "## Hardware-sizing interpretation", "",
        "- Use the real-time profiles for average CPU/GPU/power demand and the throughput profiles for compute reserve.",
        "- A viable target must keep p95 frame compute below 33.33 ms at the required 30 camera FPS, with reserve for the camera driver, ROS 2 and the autopilot link.",
        "- 4 GB is the absolute memory floor only if the final system is stripped down. The report's peak RSS/VRAM plus OS and driver reserve should be used to choose 8 GB when uncertain.",
        "- L40S percentages and power are not Jetson figures. The same exported model must be benchmarked with a target-built TensorRT engine on the Jetson before hardware freeze.",
        "", "## Unmeasured / estimated remainder", "",
        "- Physical camera exposure, sensor readout, ISP and MIPI/USB driver latency: hardware dependent and not present in a file replay.",
        "- ROS 2 transport and PX4/ArduPilot command-link latency: not active here. CPU cost is expected to be small compared with YOLO, but end-to-end latency must be measured on the selected interfaces.",
        "- Flight-control stabilization and motor response are flight-controller tasks, not onboard perception compute.",
        "- Video recording/overlay encoding is intentionally excluded from the minimum flight pipeline and should run at reduced priority or be hardware-encoded.",
        "", "See `result.json` for all p50/p95/p99 values, clocks, temperatures, power samples and software versions.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--model", type=Path, default=ROOT / "models/detector/shahed_full_best.pt")
    parser.add_argument(
        "--precision-label", choices=("FP32", "FP16", "INT8"),
        help="Precision recorded in the report; inferred from the model suffix by default",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--start-frame", type=int, default=1200)
    parser.add_argument(
        "--device", default="auto",
        help="auto, cpu, mps, CUDA index (for example 0), or cuda:N",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--profiles",
        help="Comma-separated profile names; default runs every profile",
    )
    parser.add_argument(
        "--modes", choices=("both", "throughput", "realtime"), default="both",
        help="Limit execution to throughput or 30-FPS-paced mode",
    )
    args = parser.parse_args()
    device = resolve_device(args.device)
    if is_cuda_device(device) and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    if device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but PyTorch MPS is unavailable")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    engine_backend = args.model.suffix.casefold() == ".engine"
    precision = args.precision_label or ("INT8" if engine_backend else ("FP32" if device == "cpu" else "FP16"))
    model = YOLO(str(args.model))
    if model.names.get(2) != "shahed":
        raise RuntimeError(f"unexpected model classes: {model.names}")
    probe = LoopingVideo(args.source, args.start_frame)
    source_info = {"path": str(args.source.resolve()), "width": probe.width,
                   "height": probe.height, "fps": probe.fps,
                   "frame_count": probe.frame_count, "start_frame": args.start_frame}
    probe.close()
    if source_info["width"] != 3840 or source_info["height"] != 2160:
        raise RuntimeError("benchmark source must be the 3840x2160 camera recording")
    frames = 60 if args.quick else args.frames
    warmup = 10 if args.quick else args.warmup
    definitions = [
        ("320_fp16_30hz", 320, 30.0),
        ("640_fp16_30hz", 640, 30.0),
        ("960_fp16_30hz", 960, 30.0),
        ("1920_fp16_10hz", 1920, 10.0),
        ("1920_fp16_30hz_stress", 1920, 30.0),
    ]
    if args.profiles:
        requested_profiles = {item.strip() for item in args.profiles.split(",") if item.strip()}
        known_profiles = {item[0] for item in definitions}
        unknown = requested_profiles - known_profiles
        if unknown:
            raise ValueError(f"unknown --profiles values: {sorted(unknown)}")
        definitions = [item for item in definitions if item[0] in requested_profiles]
    paced_modes = {
        "both": (False, True),
        "throughput": (False,),
        "realtime": (True,),
    }[args.modes]
    profiles = []
    for name, imgsz, inference_hz in definitions:
        display_name = name.replace("fp16", precision.casefold())
        for paced in paced_modes:
            print(f"[PIPELINE_PERF pid={os.getpid()}] profile={display_name} paced={paced}", flush=True)
            profiles.append(run_profile(
                model=model, source_path=args.source, output_dir=args.output,
                config=config, name=display_name, imgsz=imgsz, inference_hz=inference_hz,
                iterations=frames, warmup=warmup, start_frame=args.start_frame,
                paced=paced, device=device, engine_backend=engine_backend,
            ))
    if is_cuda_device(device):
        gpu_name = torch.cuda.get_device_name(0)
        gpu_capability: list[int] | None = list(torch.cuda.get_device_capability(0))
    elif device == "mps":
        gpu_name = "Apple Metal Performance Shaders"
        gpu_capability = None
    else:
        gpu_name = "CPU"
        gpu_capability = None
    result = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "camera-file replay through acquisition, YOLO, tracking, Kalman, guidance and logging; no simulation",
        "source": source_info,
        "system": {
            "hostname": platform.node(), "cpu_model": cpu_model(),
            "logical_cpus_visible": os.cpu_count(),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "gpu_name": gpu_name,
            "gpu_capability": gpu_capability,
            "inference_device": device,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
            "python": platform.python_version(),
        },
        "model": {
            "path": str(args.model.resolve()), "sha256": sha256(args.model),
            "architecture": "YOLO26n-P2",
            "parameters": 2516504 if engine_backend else int(sum(p.numel() for p in model.model.parameters())),
            "class_id": 2, "class_name": "shahed",
            "precision": precision,
            "backend": f"TensorRT {device}" if engine_backend else f"Ultralytics PyTorch {device}",
            "strides": [4.0, 8.0, 16.0, 32.0] if engine_backend else model.model.stride.tolist(),
        },
        "profiles": profiles,
        "limitations": [
            "Recorded MP4 decode is not physical camera latency.",
            "The source was originally rendered, but Gazebo is not running and contributes no measured compute.",
            "Accelerator utilization, latency and power cannot be projected directly to a different target device.",
            "The selected local backend is measured; RKNN/QAIRT performance still requires target hardware.",
            "The source contains video overlays, so detection-hit counts are pipeline sanity data, not an accuracy benchmark.",
        ],
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(markdown_report(result), encoding="utf-8")
    print(f"[PIPELINE_PERF pid={os.getpid()}] complete output={args.output}", flush=True)


if __name__ == "__main__":
    main()
