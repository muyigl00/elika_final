#!/usr/bin/env python3
"""Run isolated active radar/camera interception cases sequentially."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_suite(path: Path) -> tuple[Path, float, list[dict[str, Any]]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("tracking suite must contain a cases list")
    cases = data["cases"]
    if len(cases) != 7:
        raise ValueError(f"tracking suite must contain exactly 7 cases, got {len(cases)}")
    identifiers = [str(case.get("id", "")) for case in cases]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != 7:
        raise ValueError("case ids must be non-empty and unique")
    for case in cases:
        speed = float(case["target_speed_kmh"])
        if not 300.0 <= speed <= 600.0:
            raise ValueError(f"case {case['id']} speed must be within 300..600 km/h")
        pursuer_speed = float(case["pursuer_speed_kmh"])
        if pursuer_speed <= speed:
            raise ValueError(
                f"case {case['id']} pursuer speed must exceed target speed"
            )
    base = Path(str(data.get("base_config", "configs/intercept.yaml")))
    if not base.is_absolute():
        base = ROOT / base
    timeout = float(data.get("case_timeout_sec", 900.0))
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("case_timeout_sec must be positive")
    return base.resolve(), timeout, cases


def case_config(base: dict[str, Any], case: dict[str, Any], index: int) -> dict[str, Any]:
    config = copy.deepcopy(base)
    scenario = config["intercept"]
    speed = float(case["target_speed_kmh"])
    scenario.update(
        evaluation_only=False,
        target_speed_kmh=speed,
        pursuer_max_speed_kmh=float(case["pursuer_speed_kmh"]),
        closest_approach_m=float(case["closest_approach_m"]),
        maximum_sim_time_s=float(case.get("maximum_sim_time_s", 220.0)),
        random_seed=1000 + index,
    )
    config["target"]["yaw_deg"] = float(case.get("target_yaw_deg", 0.0))
    config["target_maneuver"].update(case.get("maneuver", {}))
    config["intercept"].update(case.get("intercept", {}))
    config["target_flight_path"].update(case.get("flight_path", {}))
    if "camera_fov_deg" in case:
        config["camera"]["horizontal_fov_deg"] = float(case["camera_fov_deg"])
    return config


def terminate_case(process: subprocess.Popen, grace_s: float = 30.0) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10.0)


def run_suite(suite_path: Path, output: Path, dry_run: bool) -> dict[str, Any]:
    base_path, case_timeout, cases = load_suite(suite_path)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "suite.yaml").write_text(
        suite_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    results: list[dict[str, Any]] = []
    if dry_run:
        for index, case in enumerate(cases, 1):
            config = case_config(base, case, index)
            results.append({
                "index": index, "id": case["id"],
                "speed_kmh": config["intercept"]["target_speed_kmh"],
                "evaluation_only": False,
            })
        summary = {"status": "dry_run", "case_count": len(results), "cases": results}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    for index, case in enumerate(cases, 1):
        case_id = str(case["id"])
        case_dir = output / f"case_{index:02d}_{case_id}"
        config_path = output / f"case_{index:02d}_{case_id}.yaml"
        config_path.write_text(
            yaml.safe_dump(case_config(base, case, index), sort_keys=False),
            encoding="utf-8",
        )
        log_path = output / f"case_{index:02d}_{case_id}.log"
        command = [
            sys.executable, str(ROOT / "scripts/intercept_sim.py"),
            "--config", str(config_path), "--output", str(case_dir),
            "--timeout-sec", str(case_timeout),
        ]
        started = time.monotonic()
        print(f"[TRACKING_SUITE] START {index:02d}/7 id={case_id}", flush=True)
        timed_out = False
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=case_timeout + 60.0)
            except subprocess.TimeoutExpired:
                timed_out = True
                terminate_case(process)
                return_code = process.returncode
            finally:
                terminate_case(process)
        result_path = case_dir / "result.json"
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        record = {
            "index": index,
            "id": case_id,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_wall_s": time.monotonic() - started,
            "termination_reason": result.get("termination_reason"),
            "frames_processed": result.get("frames_processed"),
            "frames_with_yolo_detection": result.get("frames_with_yolo_detection"),
            "camera_handoff_count": result.get("camera_handoff_count"),
            "minimum_range_m": result.get("minimum_separation_m"),
            "evaluation_only": result.get("evaluation_only", False),
            "collision_reached": result.get("collision_reached", False),
            "physical_contact_reached": result.get("physical_contact_reached", False),
            "gazebo_contact_reached": result.get("gazebo_contact_reached", False),
            "continuous_collider_contact_reached": result.get(
                "continuous_collider_contact_reached", False
            ),
            "proximity_threshold_reached": result.get(
                "proximity_threshold_reached", False
            ),
            "miss_abort_triggered": result.get("miss_abort_triggered", False),
            "directory": case_dir.name,
            "log": log_path.name,
        }
        results.append(record)
        print(
            f"[TRACKING_SUITE] END {index:02d}/7 id={case_id} "
            f"rc={return_code} reason={record['termination_reason']}", flush=True,
        )

    passed = sum(record["return_code"] == 0 for record in results)
    summary = {
        "status": "complete" if passed == len(results) else "partial_failure",
        "case_count": len(results), "passed": passed, "failed": len(results) - passed,
        "evaluation_only": False,
        "collisions": sum(bool(record["collision_reached"]) for record in results),
        "physical_contacts": sum(
            bool(record["physical_contact_reached"]) for record in results
        ),
        "gazebo_contacts": sum(
            bool(record["gazebo_contact_reached"]) for record in results
        ),
        "continuous_collider_contacts": sum(
            bool(record["continuous_collider_contact_reached"]) for record in results
        ),
        "cases": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "configs/tracking_suite.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "recordings" / f"tracking_suite_{stamp}_{os.getpid()}"
    summary = run_suite(args.suite.resolve(), output.resolve(), args.dry_run)
    print(json.dumps({"output": str(output.resolve()), **summary}, indent=2))
    if summary["status"] == "partial_failure":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
