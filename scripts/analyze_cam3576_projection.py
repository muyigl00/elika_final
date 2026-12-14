#!/usr/bin/env python3
"""Project a measured x86/CUDA replay onto a CAM-3576Q38 resource envelope.

This is deliberately a projection, not an RK3576 benchmark. CPU stages are
scaled from the measured host and CUDA inference is replaced by a 6-TOPS INT8
roofline at several assumed effective-utilization levels.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


NPU_PEAK_GOPS = 6000.0
DEADLINE_MS = 1000.0 / 30.0
SCENARIOS = {
    "optimistic": {
        "npu_efficiency": 0.50, "cpu_scale": 2.0,
        "camera_io_ms": 1.0, "rknn_overhead_ms": 1.0,
    },
    "nominal": {
        "npu_efficiency": 0.35, "cpu_scale": 3.0,
        "camera_io_ms": 2.0, "rknn_overhead_ms": 1.5,
    },
    "conservative": {
        "npu_efficiency": 0.20, "cpu_scale": 4.5,
        "camera_io_ms": 4.0, "rknn_overhead_ms": 2.5,
    },
}


def cam_latency_projection(
    profile: dict[str, Any], model_gflops: float, assumptions: dict[str, float],
) -> dict[str, float | bool]:
    stages = profile["stages"]
    cpu_stage_names = (
        "early_acquisition", "roi", "box_extract", "tracking",
        "kalman_guidance", "telemetry_logging", "yolo_preprocess",
        "yolo_postprocess",
    )
    host_search_ms = sum(float(stages[name]["mean_ms"]) for name in cpu_stage_names)
    host_tracking_ms = host_search_ms - float(stages["early_acquisition"]["mean_ms"])
    npu_ms = (
        float(model_gflops)
        / (NPU_PEAK_GOPS * assumptions["npu_efficiency"])
        * 1000.0
    )

    def phase(host_cpu_ms: float) -> dict[str, float | bool]:
        cpu_ms = host_cpu_ms * assumptions["cpu_scale"]
        total_ms = (
            assumptions["camera_io_ms"] + assumptions["rknn_overhead_ms"]
            + cpu_ms + npu_ms
        )
        return {
            "projected_cpu_ms": cpu_ms,
            "projected_npu_ms": npu_ms,
            "projected_total_ms": total_ms,
            "projected_capacity_fps": 1000.0 / total_ms,
            "margin_to_30fps_ms": DEADLINE_MS - total_ms,
            "meets_30fps": total_ms <= DEADLINE_MS,
        }

    serial_search = phase(host_search_ms)
    tracking = phase(host_tracking_ms)
    acquisition_worker_ms = (
        assumptions["camera_io_ms"]
        + float(stages["early_acquisition"]["mean_ms"])
        * assumptions["cpu_scale"]
    )
    async_critical_ms = max(
        float(tracking["projected_total_ms"]), acquisition_worker_ms
    )
    return {
        "host_search_cpu_ms": host_search_ms,
        "host_tracking_cpu_ms": host_tracking_ms,
        "search_serial": serial_search,
        "search_async": {
            "projected_cpu_ms": tracking["projected_cpu_ms"],
            "projected_npu_ms": tracking["projected_npu_ms"],
            "acquisition_worker_ms": acquisition_worker_ms,
            "projected_total_ms": async_critical_ms,
            "projected_capacity_fps": 1000.0 / async_critical_ms,
            "margin_to_30fps_ms": DEADLINE_MS - async_critical_ms,
            "meets_30fps": async_critical_ms <= DEADLINE_MS,
        },
        "tracking": tracking,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--ram-gb", type=float, default=8.0)
    args = parser.parse_args()
    source = json.loads(args.result.read_text(encoding="utf-8"))
    output = args.result.parent

    from ultralytics import YOLO

    model = YOLO(source["model"]["path"]).model
    realtime_profiles = [
        item for item in source["profiles"]
        if item["mode"] == "realtime_30fps"
    ]
    gflops_by_size = {
        int(item["imgsz"]): float(model.info(imgsz=int(item["imgsz"]), verbose=True)[3])
        for item in realtime_profiles
    }
    projections = []
    for profile in realtime_profiles:
        size = int(profile["imgsz"])
        for scenario_name, assumptions in SCENARIOS.items():
            projection = cam_latency_projection(
                profile, gflops_by_size[size], assumptions
            )
            projections.append({
                "profile": profile["profile"], "input_size": size,
                "scenario": scenario_name, "model_gflops": gflops_by_size[size],
                "assumptions": assumptions, **projection,
            })

    result = {
        "status": "complete",
        "scope": "CAM-3576Q38 analytical resource-envelope projection",
        "not_a_hardware_benchmark": True,
        "target": {
            "soc": "Rockchip RK3576", "cpu": "4x Cortex-A72 + 4x Cortex-A53",
            "npu_peak_tops_int8": 6.0, "ram_gb": args.ram_gb,
            "runtime": "RKNN INT8 (projected; not executed)",
        },
        "measurement_source": str(args.result.resolve()),
        "source_host": source["system"],
        "projections": projections,
        "limitations": [
            "No RK3576 NPU was available; RKNN kernels, operator placement and memory transfers were not measured.",
            "ARM CPU factors are explicit sensitivity assumptions, not Cortex-A72/A53 measurements.",
            "INT8 quantization accuracy has not yet been calibrated or validated.",
            "Physical MIPI/ISP latency and power are not present in the replay.",
            "Detection-hit counts from the overlaid replay are not an accuracy benchmark.",
        ],
    }
    (output / "cam3576_projection.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "cam3576_projection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "input_size", "scenario", "model_gflops", "phase",
            "cpu_ms", "npu_ms", "total_ms", "capacity_fps",
            "margin_to_30fps_ms", "meets_30fps",
        ])
        for item in projections:
            for phase in ("search_serial", "search_async", "tracking"):
                value = item[phase]
                writer.writerow([
                    item["input_size"], item["scenario"], item["model_gflops"], phase,
                    value["projected_cpu_ms"], value["projected_npu_ms"],
                    value["projected_total_ms"], value["projected_capacity_fps"],
                    value["margin_to_30fps_ms"], value["meets_30fps"],
                ])

    lines = [
        "# CAM-3576Q38 performance projection", "",
        "> This is not a CAM hardware benchmark. It combines measured pipeline stages",
        "> with explicit ARM/NPU assumptions. Final acceptance requires RKNN on the board.", "",
        "## Target envelope", "",
        f"- 8 CPU cores (4x Cortex-A72 + 4x Cortex-A53)",
        f"- {args.ram_gb:g} GB RAM allocation",
        "- 6 TOPS peak NPU, projected as INT8 RKNN",
        "- 30 FPS deadline: 33.33 ms", "",
        "## Projection", "",
        "| Input | Scenario | Phase | CPU ms | NPU ms | Total ms | Capacity FPS | 30 FPS |",
        "|---:|---|---|---:|---:|---:|---:|:---:|",
    ]
    for item in projections:
        for phase in ("search_serial", "search_async", "tracking"):
            value = item[phase]
            lines.append(
                f"| {item['input_size']} | {item['scenario']} | {phase} | "
                f"{value['projected_cpu_ms']:.2f} | {value['projected_npu_ms']:.2f} | "
                f"{value['projected_total_ms']:.2f} | "
                f"{value['projected_capacity_fps']:.1f} | "
                f"{'yes' if value['meets_30fps'] else 'no'} |"
            )
    lines.extend([
        "", "## Assumptions", "",
        "- Optimistic: 50% effective NPU peak, 2.0x host CPU-stage time.",
        "- Nominal: 35% effective NPU peak, 3.0x host CPU-stage time.",
        "- Conservative: 20% effective NPU peak, 4.5x host CPU-stage time.",
        "- Search includes candidate acquisition; tracking excludes it after handoff.",
        "- `search_serial` is the current blocking implementation. `search_async`",
        "  projects candidate acquisition on a separate bounded CPU worker and reports",
        "  the slower of the tracking path and acquisition-worker cadence.",
        "- Camera/ISP and RKNN overhead allowances are included per scenario.", "",
        "## Decision rule", "",
        "Use a mode only if the nominal projection meets 30 FPS and the real board",
        "later demonstrates p95 below 33.33 ms with at least 25% reserve. INT8 mAP and",
        "small-target detection range must be compared against FP16 before acceptance.", "",
    ])
    (output / "cam3576_projection.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(output / "cam3576_projection.md")


if __name__ == "__main__":
    main()
