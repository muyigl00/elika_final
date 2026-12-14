#!/usr/bin/env python3
"""Summarize operational quality of equal-scenario INT8 interception runs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def event_value(event: dict[str, Any] | None, key: str) -> Any:
    return None if event is None else event.get(key)


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, int)):
        return f"{value:.{digits}f}"
    return str(value)


def analyze(run_dir: Path) -> dict[str, Any]:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    confidences = []
    attempts = 0
    detections = 0
    with (run_dir / "frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame.get("inference_attempted"):
                attempts += 1
            detection = frame.get("yolo_detection")
            if detection is not None:
                detections += 1
                confidences.append(float(detection["confidence"]))
    events = result["events"]
    timing = result["performance"]["stage_timings_ms"].get("yolo_model", {})
    return {
        "size": int(result["detector"]["inference_size"]),
        "backend": result["detector"].get("backend"),
        "termination": result["termination_reason"],
        "physical_contact": result["physical_contact_reached"],
        "minimum_separation_m": result["minimum_separation_m"],
        "handoff_distance_m": event_value(events.get("camera_handoff"), "separation_m"),
        "first_yolo_distance_m": event_value(events.get("first_visual_detection"), "separation_m"),
        "first_yolo_confidence": event_value(events.get("first_visual_detection"), "confidence"),
        "confirmed_distance_m": event_value(events.get("confirmed_visual_track"), "separation_m"),
        "attempts": attempts,
        "detections": detections,
        "detection_rate": detections / attempts if attempts else None,
        "confidence_mean": statistics.fmean(confidences) if confidences else None,
        "confidence_p50": statistics.median(confidences) if confidences else None,
        "yolo_mean_ms": timing.get("mean"),
        "yolo_p95_ms": timing.get("p95"),
        "optical_flow_updates": result["optical_flow_updates"],
        "optical_flow_failures": result["optical_flow_failures"],
        "run_dir": str(run_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    rows = sorted((analyze(path.resolve()) for path in args.runs), key=lambda row: row["size"])
    payload = {
        "status": "complete",
        "comparison_scope": "one identical Gazebo scenario per TensorRT INT8 input size",
        "accuracy_warning": (
            "Operational simulation comparison, not labeled real-camera mAP. "
            "TensorRT INT8 quantization behavior is not identical to RKNN INT8."
        ),
        "runs": rows,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "quality_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# TensorRT INT8 – operational quality comparison", "",
        "All three runs use the same scenario, seeds, camera and controller. Only the static",
        "TensorRT INT8 input size changes. This evaluates end-to-end simulated behavior; it",
        "is not a labeled real-camera mAP benchmark and does not emulate RKNN numerics.", "",
        "| Input | End | Contact | Min m | First YOLO m / conf | Confirmed m | Detection frames | Confidence mean | YOLO mean / p95 ms |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['size']} | {row['termination']} | {fmt(row['physical_contact'])} | "
            f"{fmt(row['minimum_separation_m'])} | {fmt(row['first_yolo_distance_m'])} / "
            f"{fmt(row['first_yolo_confidence'], 3)} | {fmt(row['confirmed_distance_m'])} | "
            f"{row['detections']}/{row['attempts']} ({fmt(100 * row['detection_rate'] if row['detection_rate'] is not None else None, 1)}%) | "
            f"{fmt(row['confidence_mean'], 3)} | {fmt(row['yolo_mean_ms'])} / {fmt(row['yolo_p95_ms'])} |"
        )
    lines.extend([
        "", "## Interpretation guardrails", "",
        "- A physical contact is necessary but not sufficient evidence of detector quality,",
        "  because the validated 10-pixel candidate handoff can start camera-only navigation",
        "  before the first semantic YOLO detection.",
        "- Detection distance, confidence continuity and confirmed-track distance therefore",
        "  carry more information than collision outcome alone.",
        "- Final CAM-3576Q38 acceptance requires an RKNN INT8 export and a labeled real-camera",
        "  dataset with mAP/recall, false-positive and first-detection-distance evaluation.", "",
    ])
    (output / "QUALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[INT8_QUALITY] report={output / 'QUALITY_REPORT.md'}")


if __name__ == "__main__":
    main()
