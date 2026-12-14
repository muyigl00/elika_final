#!/usr/bin/env python3
"""Radar-cued Shahed fly-by interception and visual tracking scenario."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import yaml

from acquisition_pipeline import (
    ClassificationTracker, ConstantVelocityKalman2D, ConstantVelocityKalman3D,
    EarlyAcquisition, OpticalFlowPointTracker, crop_box_roi,
)
from benchmark import Video, draw_boxes, stop_processes
from gazebo_service_client import GazeboServiceClient
from world_builder import WORLD_NAME, build_intercept_world


ROOT = Path(__file__).resolve().parents[1]

DEBUG_PHASES = (
    "standby", "radar_guidance", "camera_candidate", "camera_yolo",
    "camera_confirmed",
)
# OpenCV uses BGR. The same colors identify phases in camera borders and
# pursuer trajectory segments in the combined top-down recording.
PHASE_COLORS = {
    "standby": (145, 145, 145),
    "radar_guidance": (255, 145, 45),
    "camera_candidate": (30, 210, 255),
    "camera_yolo": (230, 80, 230),
    "camera_confirmed": (70, 220, 90),
}


def debug_phase(
    launched: bool, guidance_source: str, first_visual_detection: bool,
    confirmed_visual_track: bool,
) -> str:
    """Return one mutually exclusive recording/debug phase."""
    if not launched:
        return "standby"
    if guidance_source != "camera":
        return "radar_guidance"
    if confirmed_visual_track:
        return "camera_confirmed"
    if first_visual_detection:
        return "camera_yolo"
    return "camera_candidate"


def timing_summary(values: list[float]) -> dict[str, float | int | None]:
    """Compact deterministic latency summary without a NumPy dependency."""
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "maximum": None}
    ordered = sorted(float(value) for value in values)

    def percentile(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]

    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "maximum": ordered[-1],
    }


def add_phase_overlay(image, phase: str):
    """Add a prominent phase border/banner and return the annotated image."""
    import cv2

    color = PHASE_COLORS[phase]
    output = image.copy()
    border = max(4, round(min(output.shape[:2]) * 0.006))
    cv2.rectangle(output, (1, 1), (output.shape[1] - 2, output.shape[0] - 2),
                  color, border, cv2.LINE_AA)
    label = f"PHASE: {phase.upper()}"
    (text_width, text_height), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2
    )
    x1 = output.shape[1] - text_width - 34
    cv2.rectangle(output, (x1 - 12, 10), (output.shape[1] - 10, text_height + 30),
                  (0, 0, 0), -1)
    cv2.putText(output, label, (x1, text_height + 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.72, color, 2, cv2.LINE_AA)
    return output


def positive(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def load_intercept_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = (
        "intercept", "rendering", "camera", "acquisition", "classification", "tracking",
        "detector", "target", "target_maneuver", "target_flight_path",
        "physical_contact", "deployment_target", "output",
    )
    if not isinstance(config, dict) or any(not isinstance(config.get(key), dict) for key in required):
        raise ValueError("intercept config is missing a required mapping")
    scenario = config["intercept"]
    scenario["evaluation_only"] = bool(scenario.get("evaluation_only", False))
    for key in (
        "radar_radius_m", "initial_target_radius_m", "closest_approach_m",
        "altitude_m", "target_speed_kmh", "pursuer_max_speed_kmh",
        "collision_distance_m", "miss_abort_arm_distance_m",
        "miss_abort_growth_m", "radar_rate_hz",
        "radar_position_noise_std_m", "kalman_acceleration_std_mps2",
        "control_rate_hz", "maximum_sim_time_s",
    ):
        scenario[key] = positive(scenario[key], f"intercept.{key}")
    if not scenario["closest_approach_m"] < scenario["radar_radius_m"] < scenario["initial_target_radius_m"]:
        raise ValueError("require closest approach < radar radius < initial target radius")
    if scenario["pursuer_max_speed_kmh"] <= scenario["target_speed_kmh"]:
        raise ValueError("pursuer must be faster than the target")
    scenario["miss_abort_consecutive_frames"] = int(
        scenario["miss_abort_consecutive_frames"]
    )
    if scenario["miss_abort_consecutive_frames"] < 1:
        raise ValueError("intercept.miss_abort_consecutive_frames must be positive")
    scenario["random_seed"] = int(scenario["random_seed"])
    launch_trigger = str(scenario.get("launch_trigger", "radar_entry"))
    if launch_trigger not in {"radar_entry", "after_target_x"}:
        raise ValueError("intercept.launch_trigger must be radar_entry or after_target_x")
    scenario["launch_trigger"] = launch_trigger
    scenario["launch_after_target_x_m"] = float(
        scenario.get("launch_after_target_x_m", 0.0)
    )
    if not math.isfinite(scenario["launch_after_target_x_m"]):
        raise ValueError("intercept.launch_after_target_x_m must be finite")
    maneuver = config["target_maneuver"]
    for key in (
        "speed_variation_kmh", "speed_change_interval_s", "lateral_amplitude_m",
        "lateral_change_interval_s", "altitude_amplitude_m",
        "altitude_change_interval_s", "transition_duration_s",
    ):
        maneuver[key] = positive(maneuver[key], f"target_maneuver.{key}")
    maneuver["random_seed"] = int(maneuver["random_seed"])
    if maneuver["speed_variation_kmh"] >= scenario["target_speed_kmh"]:
        raise ValueError("target speed variation must stay below nominal target speed")
    shortest_interval = min(
        maneuver["speed_change_interval_s"], maneuver["lateral_change_interval_s"],
        maneuver["altitude_change_interval_s"],
    )
    if maneuver["transition_duration_s"] >= shortest_interval:
        raise ValueError("target maneuver transition must be shorter than every interval")
    flight_path = config["target_flight_path"]
    flight_path["mode"] = str(flight_path.get("mode", "held_offsets"))
    if flight_path["mode"] not in {"held_offsets", "coordinated_turns"}:
        raise ValueError("target_flight_path.mode is unsupported")
    flight_path["max_bank_deg"] = positive(
        flight_path.get("max_bank_deg", 35.0), "target_flight_path.max_bank_deg"
    )
    if flight_path["max_bank_deg"] > 45.0:
        raise ValueError("target_flight_path.max_bank_deg must not exceed 45 degrees")
    flight_path["align_yaw_to_velocity"] = bool(
        flight_path.get("align_yaw_to_velocity", False)
    )
    segments = flight_path.get("segments", [])
    if not isinstance(segments, list):
        raise ValueError("target_flight_path.segments must be a list")
    previous_end = -math.inf
    normalized_segments = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"target flight segment {index} must be a mapping")
        start_s = float(segment["start_s"])
        duration_s = positive(segment["duration_s"], "flight segment duration_s")
        bank_deg = float(segment["bank_deg"])
        ramp_s = positive(segment.get("ramp_s", 2.0), "flight segment ramp_s")
        if not all(math.isfinite(value) for value in (start_s, bank_deg)) or start_s < 0.0:
            raise ValueError("target flight segment values must be finite and non-negative")
        if abs(bank_deg) > flight_path["max_bank_deg"]:
            raise ValueError("target flight segment exceeds configured max bank")
        if 2.0 * ramp_s > duration_s:
            raise ValueError("target flight segment ramps exceed its duration")
        if start_s < previous_end:
            raise ValueError("target flight segments must not overlap")
        previous_end = start_s + duration_s
        normalized_segments.append({
            "start_s": start_s, "duration_s": duration_s,
            "bank_deg": bank_deg, "ramp_s": ramp_s,
        })
    flight_path["segments"] = normalized_segments
    camera = config["camera"]
    camera["width"], camera["height"] = int(camera["width"]), int(camera["height"])
    for key in ("fps", "horizontal_fov_deg", "far_clip_m"):
        camera[key] = positive(camera[key], f"camera.{key}")
    if camera["width"] < 320 or camera["height"] < 256:
        raise ValueError("camera resolution is too small")
    if camera["far_clip_m"] <= scenario["initial_target_radius_m"]:
        raise ValueError("camera far clip must exceed initial target radius")
    if str(camera.get("shutter_type", "")).casefold() != "global":
        raise ValueError("intercept camera must use a global shutter")
    for key in ("pixel_pitch_um", "sensor_width_mm", "sensor_height_mm",
                "lens_focal_length_mm"):
        camera[key] = positive(camera[key], f"camera.{key}")
    expected_sensor_width_mm = camera["width"] * camera["pixel_pitch_um"] / 1000.0
    expected_sensor_height_mm = camera["height"] * camera["pixel_pitch_um"] / 1000.0
    if not math.isclose(camera["sensor_width_mm"], expected_sensor_width_mm,
                        rel_tol=0.01):
        raise ValueError("camera sensor width conflicts with resolution and pixel pitch")
    if not math.isclose(camera["sensor_height_mm"], expected_sensor_height_mm,
                        rel_tol=0.01):
        raise ValueError("camera sensor height conflicts with resolution and pixel pitch")
    derived_focal_mm = camera["sensor_width_mm"] / (
        2.0 * math.tan(math.radians(camera["horizontal_fov_deg"]) / 2.0)
    )
    if not math.isclose(camera["lens_focal_length_mm"], derived_focal_mm,
                        rel_tol=0.03):
        raise ValueError("camera lens focal length conflicts with horizontal FOV")
    if config["rendering"].get("engine") != "ogre2" or not config["rendering"].get("headless"):
        raise ValueError("intercept rendering must use headless ogre2")
    physical_contact = config["physical_contact"]
    physical_contact["enabled"] = bool(physical_contact.get("enabled", True))
    physical_contact["continuous_detection"] = bool(
        physical_contact.get("continuous_detection", True)
    )
    box_size = physical_contact.get("target_box_size_m")
    if not isinstance(box_size, list) or len(box_size) != 3:
        raise ValueError("physical_contact.target_box_size_m must contain three values")
    physical_contact["target_box_size_m"] = [
        positive(value, "physical_contact.target_box_size_m") for value in box_size
    ]
    for key in ("pursuer_radius_m", "sensor_rate_hz"):
        physical_contact[key] = positive(
            physical_contact[key], f"physical_contact.{key}"
        )
    detector = config["detector"]
    detector["inference_size"] = int(detector["inference_size"])
    detector["roi_size_px"] = int(detector["roi_size_px"])
    for key, fallback in (
        ("acquisition_inference_size", detector["inference_size"]),
        ("acquisition_roi_size_px", detector["roi_size_px"]),
        ("tracking_inference_size", detector["inference_size"]),
        ("tracking_roi_size_px", detector["roi_size_px"]),
    ):
        detector[key] = int(detector.get(key, fallback))
        if detector[key] < 32:
            raise ValueError(f"detector.{key} must be at least 32 pixels")
    detector["inference_fps"] = positive(detector["inference_fps"], "detector.inference_fps")
    if detector["inference_fps"] > camera["fps"]:
        raise ValueError("detector.inference_fps must not exceed camera.fps")
    for key in ("confidence_threshold", "iou_threshold"):
        detector[key] = positive(detector[key], f"detector.{key}")
    classification = config["classification"]
    classification["handoff_mode"] = str(
        classification.get("handoff_mode", "candidate")
    )
    if classification["handoff_mode"] not in {
        "candidate", "first_yolo", "stable_yolo"
    }:
        raise ValueError(
            "classification.handoff_mode must be candidate, first_yolo or stable_yolo"
        )
    classification["candidate_handoff_min_area_px"] = int(
        classification.get("candidate_handoff_min_area_px", 10)
    )
    if classification["candidate_handoff_min_area_px"] < 1:
        raise ValueError("classification.candidate_handoff_min_area_px must be positive")
    classification["candidate_handoff_requires_confirmation"] = bool(
        classification.get("candidate_handoff_requires_confirmation", True)
    )
    classification["candidate_handoff_stable_frames"] = int(
        classification.get("candidate_handoff_stable_frames", 5)
    )
    if classification["candidate_handoff_stable_frames"] < 1:
        raise ValueError("classification.candidate_handoff_stable_frames must be positive")
    tracking = config["tracking"]
    for key in (
        "visual_kalman_acceleration_std_px_s2",
        "visual_kalman_measurement_noise_std_px",
        "visual_kalman_max_velocity_px_s",
        "visual_world_kalman_acceleration_std_mps2",
        "visual_range_fraction_noise",
        "visual_min_position_noise_m",
        "maneuver_prediction_horizon_s",
        "radar_intercept_smoothing_time_constant_s",
        "radar_gimbal_smoothing_time_constant_s",
        "radar_gimbal_max_rate_deg_s",
        "terminal_full_frame_range_m",
        "proportional_navigation_gain",
        "maximum_navigation_turn_rate_deg_s",
        "terminal_course_lock_bbox_width_px",
        "terminal_course_lock_center_error_px",
        "terminal_course_lock_los_rate_deg_s",
    ):
        tracking[key] = positive(tracking[key], f"tracking.{key}")
    for section, key in ((detector, "weights"), (config["target"], "model_sdf")):
        candidate = Path(str(section[key]))
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        section[key] = str(candidate.resolve())
    output = config["output"]
    output["video_fps"] = positive(output["video_fps"], "output.video_fps")
    output["radar_width"] = int(output["radar_width"])
    output["radar_height"] = int(output["radar_height"])
    return config


def quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def pose_request(name: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> str:
    qx, qy, qz, qw = quaternion(roll, pitch, yaw)
    return (
        f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
        f'orientation: {{x: {qx}, y: {qy}, z: {qz}, w: {qw}}}'
    )


def center_roi(frame, size: int):
    height, width = frame.shape[:2]
    size = min(int(size), height, width)
    x = (width - size) // 2
    y = (height - size) // 2
    return frame[y:y + size, x:x + size], (x, y)


def camera_handoff_ready(
    guidance_source: str,
    track: dict[str, Any],
    candidate: Any | None = None,
    mode: str = "stable_yolo",
    candidate_min_area_px: int = 1,
    candidate_requires_confirmation: bool = False,
    candidate_stable_frames: int = 1,
    candidate_required_stable_frames: int = 1,
) -> bool:
    """Return whether the selected experiment may latch camera guidance."""
    if guidance_source != "radar":
        return False
    if mode == "candidate":
        return (
            candidate is not None
            and int(candidate.blob_area_px) >= int(candidate_min_area_px)
            and (
                not candidate_requires_confirmation
                or bool(candidate.confirmed)
            )
            and candidate_stable_frames >= candidate_required_stable_frames
        )
    if mode == "first_yolo":
        return bool(track.get("classification_hit"))
    if mode == "stable_yolo":
        return (
            bool(track.get("classification_hit"))
            and bool(track.get("classification_stable"))
        )
    raise ValueError(f"unsupported camera handoff mode: {mode}")


def optical_yaw_correction(pixel_x: float, image_width: int, focal_px: float) -> float:
    """Return the Gazebo-camera yaw correction for an image-space target.

    The observer model's camera axis is mirrored relative to increasing image
    x, hence a target to the right requires a negative world-yaw correction.
    """
    if image_width <= 0 or focal_px <= 0.0:
        raise ValueError("image width and focal length must be positive")
    return -math.atan2(float(pixel_x) - image_width / 2.0, float(focal_px))


def optical_pitch_correction(pixel_y: float, image_height: int, focal_px: float) -> float:
    """Return Gazebo pitch correction; positive image y points downward."""
    if image_height <= 0 or focal_px <= 0.0:
        raise ValueError("image height and focal length must be positive")
    return math.atan2(float(pixel_y) - image_height / 2.0, float(focal_px))


class MissAbortMonitor:
    """Confirm a missed intercept from sustained, increasing 3D separation."""

    def __init__(self, arm_distance_m: float, growth_m: float, consecutive_frames: int):
        self.arm_distance_m = positive(arm_distance_m, "arm_distance_m")
        self.growth_m = positive(growth_m, "growth_m")
        self.consecutive_frames = int(consecutive_frames)
        if self.consecutive_frames < 1:
            raise ValueError("consecutive_frames must be positive")
        self.minimum_distance_m = math.inf
        self.previous_distance_m: float | None = None
        self.opening_frames = 0
        self.armed = False

    def update(self, distance_m: float) -> bool:
        distance = positive(distance_m, "distance_m")
        self.minimum_distance_m = min(self.minimum_distance_m, distance)
        self.armed = self.armed or self.minimum_distance_m <= self.arm_distance_m
        beyond_growth = distance >= self.minimum_distance_m + self.growth_m
        opening = (
            self.previous_distance_m is not None
            and distance > self.previous_distance_m
        )
        if self.armed and beyond_growth and opening:
            self.opening_frames += 1
        else:
            self.opening_frames = 0
        self.previous_distance_m = distance
        return self.opening_frames >= self.consecutive_frames

    def snapshot(self) -> dict[str, Any]:
        return {
            "armed": self.armed,
            "minimum_distance_m": self.minimum_distance_m,
            "opening_frames": self.opening_frames,
            "required_opening_frames": self.consecutive_frames,
            "growth_threshold_m": self.growth_m,
            "arm_distance_m": self.arm_distance_m,
        }


def _maneuver_level(seed: int, channel: int, index: int, amplitude: float) -> float:
    """Return a reproducible bounded level without mutable RNG state."""
    if index <= 0:
        return 0.0
    value = (int(seed) ^ (channel * 0x9E3779B9) ^ (index * 0x85EBCA6B)) & 0xFFFFFFFF
    value ^= (value << 13) & 0xFFFFFFFF
    value ^= value >> 17
    value ^= (value << 5) & 0xFFFFFFFF
    unit = (value & 0xFFFFFFFF) / 0xFFFFFFFF
    return float(amplitude) * (2.0 * unit - 1.0)


def _held_maneuver_state(
    time_s: float, interval_s: float, transition_s: float, amplitude: float,
    seed: int, channel: int,
) -> tuple[float, float, float]:
    """Return level, derivative and time integral for occasional maneuvers."""
    t = max(0.0, float(time_s))
    interval = positive(interval_s, "maneuver interval")
    transition = positive(transition_s, "maneuver transition")
    if transition >= interval:
        raise ValueError("maneuver transition must be shorter than interval")
    hold = interval - transition
    cycle = int(t // interval)
    local_time = t - cycle * interval

    integral = 0.0
    for completed in range(cycle):
        current = _maneuver_level(seed, channel, completed, amplitude)
        following = _maneuver_level(seed, channel, completed + 1, amplitude)
        integral += hold * current + transition * (current + following) / 2.0

    current = _maneuver_level(seed, channel, cycle, amplitude)
    following = _maneuver_level(seed, channel, cycle + 1, amplitude)
    if local_time <= hold:
        return current, 0.0, integral + current * local_time

    tau = local_time - hold
    phase = math.pi * tau / transition
    blend = 0.5 - 0.5 * math.cos(phase)
    derivative = (following - current) * 0.5 * math.pi / transition * math.sin(phase)
    transition_integral = (
        current * tau
        + (following - current)
        * (0.5 * tau - 0.5 * transition / math.pi * math.sin(phase))
    )
    return (
        current + (following - current) * blend,
        derivative,
        integral + current * hold + transition_integral,
    )


def maneuvering_target_state(
    initial_x_m: float,
    center_y_m: float,
    center_z_m: float,
    nominal_speed_mps: float,
    time_s: float,
    maneuver: dict[str, Any],
) -> tuple[list[float], list[float], float]:
    """Return a target with occasional smooth changes and long steady holds."""
    speed_amplitude = float(maneuver["speed_variation_kmh"]) / 3.6
    t = float(time_s)
    transition = float(maneuver["transition_duration_s"])
    seed = int(maneuver["random_seed"])
    speed_offset, _acceleration, speed_offset_integral = _held_maneuver_state(
        t, maneuver["speed_change_interval_s"], transition,
        speed_amplitude, seed, 1,
    )
    lateral_offset, vy, _lateral_integral = _held_maneuver_state(
        t, maneuver["lateral_change_interval_s"], transition,
        float(maneuver["lateral_amplitude_m"]), seed, 2,
    )
    altitude_offset, vz, _altitude_integral = _held_maneuver_state(
        t, maneuver["altitude_change_interval_s"], transition,
        float(maneuver["altitude_amplitude_m"]), seed, 3,
    )
    speed = nominal_speed_mps + speed_offset
    x = initial_x_m + nominal_speed_mps * t + speed_offset_integral
    y = center_y_m + lateral_offset
    z = center_z_m + altitude_offset
    return [x, y, z], [speed, vy, vz], speed


def scheduled_bank_deg(time_s: float, flight_path: dict[str, Any]) -> float:
    """Return a cosine-ramped bank command for coordinated target turns."""
    time_value = float(time_s)
    for segment in flight_path["segments"]:
        start = float(segment["start_s"])
        duration = float(segment["duration_s"])
        if not start <= time_value <= start + duration:
            continue
        local = time_value - start
        ramp = float(segment["ramp_s"])
        factor = 1.0
        if local < ramp:
            factor = 0.5 - 0.5 * math.cos(math.pi * local / ramp)
        elif local > duration - ramp:
            remaining = duration - local
            factor = 0.5 - 0.5 * math.cos(math.pi * remaining / ramp)
        return float(segment["bank_deg"]) * factor
    return 0.0


def coordinated_target_step(
    position_xyz: list[float] | tuple[float, float, float],
    heading_rad: float,
    center_altitude_m: float,
    nominal_speed_mps: float,
    time_s: float,
    dt_s: float,
    maneuver: dict[str, Any],
    flight_path: dict[str, Any],
) -> tuple[list[float], list[float], float, float, float, float | None]:
    """Advance a level coordinated turn constrained by commanded bank angle."""
    dt = positive(dt_s, "dt_s")
    transition = float(maneuver["transition_duration_s"])
    seed = int(maneuver["random_seed"])
    speed_offset, _acceleration, _integral = _held_maneuver_state(
        time_s, maneuver["speed_change_interval_s"], transition,
        float(maneuver["speed_variation_kmh"]) / 3.6, seed, 1,
    )
    altitude_offset, vertical_velocity, _altitude_integral = _held_maneuver_state(
        time_s, maneuver["altitude_change_interval_s"], transition,
        float(maneuver["altitude_amplitude_m"]), seed, 3,
    )
    speed = nominal_speed_mps + speed_offset
    bank_deg = scheduled_bank_deg(time_s, flight_path)
    bank_rad = math.radians(bank_deg)
    turn_rate = 9.80665 * math.tan(bank_rad) / speed
    new_heading = float(heading_rad) + turn_rate * dt
    midpoint_heading = float(heading_rad) + 0.5 * turn_rate * dt
    position = [float(value) for value in position_xyz]
    position[0] += speed * math.cos(midpoint_heading) * dt
    position[1] += speed * math.sin(midpoint_heading) * dt
    position[2] = float(center_altitude_m) + altitude_offset
    velocity = [
        speed * math.cos(new_heading), speed * math.sin(new_heading), vertical_velocity
    ]
    radius = None
    if abs(turn_rate) > 1e-12:
        radius = abs(speed / turn_rate)
    return position, velocity, speed, new_heading, bank_deg, radius


def predict_intercept_point(
    pursuer_xy: list[float] | tuple[float, float],
    target_xy: list[float] | tuple[float, float],
    target_velocity_xy: list[float] | tuple[float, float],
    pursuer_speed_mps: float,
) -> tuple[float, list[float]]:
    """Solve the constant-velocity interception time and crossing point."""
    px, py = map(float, pursuer_xy)
    tx, ty = map(float, target_xy)
    vx, vy = map(float, target_velocity_xy)
    speed = positive(pursuer_speed_mps, "pursuer_speed_mps")
    rx, ry = tx - px, ty - py
    a = vx * vx + vy * vy - speed * speed
    b = 2.0 * (rx * vx + ry * vy)
    c = rx * rx + ry * ry
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            raise ValueError("no finite intercept solution")
        roots = [-c / b]
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            raise ValueError("target cannot be intercepted at the configured speed")
        root = math.sqrt(discriminant)
        roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    positive_roots = [value for value in roots if math.isfinite(value) and value > 0.0]
    if not positive_roots:
        raise ValueError("intercept lies in the past")
    time_to_intercept = min(positive_roots)
    return time_to_intercept, [tx + vx * time_to_intercept, ty + vy * time_to_intercept]


def predict_bounded_intercept_point(
    pursuer_xyz: list[float] | tuple[float, float, float],
    target_xyz: list[float] | tuple[float, float, float],
    target_velocity_xyz: list[float] | tuple[float, float, float],
    pursuer_speed_mps: float,
    maneuver_prediction_horizon_s: float,
) -> tuple[float, list[float]]:
    """Predict a 3D lead point without extrapolating bounded motion forever.

    Along-track motion determines the full intercept ETA. Cross-track and
    vertical velocity are deliberately forecast only over a short horizon;
    the continuously updated filters then move the lead point as the target
    maneuvers.
    """
    if len(pursuer_xyz) != 3 or len(target_xyz) != 3 or len(target_velocity_xyz) != 3:
        raise ValueError("3D intercept inputs must contain three values")
    pursuer = [float(value) for value in pursuer_xyz]
    target = [float(value) for value in target_xyz]
    velocity = [float(value) for value in target_velocity_xyz]
    speed = positive(pursuer_speed_mps, "pursuer_speed_mps")
    horizon = positive(maneuver_prediction_horizon_s, "maneuver_prediction_horizon_s")
    # A noisy monocular range update must not make the solver singular by
    # briefly estimating an impossible target speed above pursuer speed.
    along_velocity = max(-0.95 * speed, min(0.95 * speed, velocity[0]))
    cross_velocity = max(-0.5 * speed, min(0.5 * speed, velocity[1]))
    vertical_velocity = max(-0.5 * speed, min(0.5 * speed, velocity[2]))
    eta, _ = predict_intercept_point(
        pursuer[:2], target[:2], [along_velocity, 0.0], speed
    )
    point = target[:]
    for _iteration in range(5):
        bounded_time = min(eta, horizon)
        point = [
            target[0] + along_velocity * eta,
            target[1] + cross_velocity * bounded_time,
            target[2] + vertical_velocity * bounded_time,
        ]
        eta = math.dist(pursuer, point) / speed
    return eta, point


def camera_detection_world_ray(
    pixel_x: float, pixel_y: float, image_width: int, image_height: int,
    focal_px: float, camera_yaw_rad: float, camera_pitch_rad: float,
) -> list[float]:
    """Convert a detected image center into a unit world-frame bearing."""
    if image_width <= 0 or image_height <= 0 or focal_px <= 0.0:
        raise ValueError("camera geometry must be positive")
    horizontal = math.atan2(float(pixel_x) - image_width / 2.0, focal_px)
    vertical_down = math.atan2(float(pixel_y) - image_height / 2.0, focal_px)
    yaw = float(camera_yaw_rad) - horizontal
    elevation = -(float(camera_pitch_rad) + vertical_down)
    return [
        math.cos(elevation) * math.cos(yaw),
        math.cos(elevation) * math.sin(yaw),
        math.sin(elevation),
    ]


def world_vector_to_body(
    vector_xyz: list[float] | tuple[float, float, float],
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
) -> list[float]:
    """Rotate a world-frame vector into an SDF model's local frame."""
    x, y, z = map(float, vector_xyz)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    # Inverse of the SDF roll-pitch-yaw rotation Rz(yaw) Ry(pitch) Rx(roll).
    yaw_x, yaw_y, yaw_z = cy * x + sy * y, -sy * x + cy * y, z
    pitch_x = cp * yaw_x - sp * yaw_z
    pitch_y = yaw_y
    pitch_z = sp * yaw_x + cp * yaw_z
    return [pitch_x, cr * pitch_y + sr * pitch_z, -sr * pitch_y + cr * pitch_z]


def swept_sphere_box_contact(
    previous_sphere_xyz: list[float] | tuple[float, float, float],
    current_sphere_xyz: list[float] | tuple[float, float, float],
    previous_box_xyz: list[float] | tuple[float, float, float],
    current_box_xyz: list[float] | tuple[float, float, float],
    box_size_xyz: list[float] | tuple[float, float, float],
    sphere_radius_m: float,
    box_rpy_rad: list[float] | tuple[float, float, float],
) -> dict[str, Any]:
    """Conservative continuous sphere-vs-oriented-box collision detection.

    Relative motion is transformed into the box frame and intersected with the
    box expanded by the sphere radius. This prevents fast set-pose motion from
    tunnelling completely through Gazebo's discrete contact sampling.
    """
    if any(len(values) != 3 for values in (
        previous_sphere_xyz, current_sphere_xyz, previous_box_xyz,
        current_box_xyz, box_size_xyz, box_rpy_rad,
    )):
        raise ValueError("swept collision inputs must contain three values")
    radius = positive(sphere_radius_m, "sphere_radius_m")
    half_extents = [positive(value, "box_size_xyz") / 2.0 + radius
                    for value in box_size_xyz]
    previous_relative = [
        float(previous_sphere_xyz[index]) - float(previous_box_xyz[index])
        for index in range(3)
    ]
    current_relative = [
        float(current_sphere_xyz[index]) - float(current_box_xyz[index])
        for index in range(3)
    ]
    roll, pitch, yaw = map(float, box_rpy_rad)
    start = world_vector_to_body(previous_relative, roll, pitch, yaw)
    end = world_vector_to_body(current_relative, roll, pitch, yaw)
    delta = [end[index] - start[index] for index in range(3)]
    entry, exit_fraction = 0.0, 1.0
    for coordinate, change, extent in zip(start, delta, half_extents):
        if abs(change) < 1e-12:
            if coordinate < -extent or coordinate > extent:
                return {"contact": False, "fraction": None}
            continue
        low = (-extent - coordinate) / change
        high = (extent - coordinate) / change
        if low > high:
            low, high = high, low
        entry = max(entry, low)
        exit_fraction = min(exit_fraction, high)
        if entry > exit_fraction:
            return {"contact": False, "fraction": None}
    if exit_fraction < 0.0 or entry > 1.0:
        return {"contact": False, "fraction": None}
    fraction = max(0.0, min(1.0, entry))
    return {
        "contact": True,
        "fraction": fraction,
        "relative_position_box_frame_m": [
            start[index] + fraction * delta[index] for index in range(3)
        ],
    }


def limited_angle_step(current: float, desired: float, maximum_step: float) -> float:
    """Move a wrapped angle toward a desired angle by at most one step."""
    limit = positive(maximum_step, "maximum_step")
    error = (float(desired) - float(current) + math.pi) % (2.0 * math.pi) - math.pi
    return float(current) + max(-limit, min(limit, error))


def smooth_angle_step(
    current: float, desired: float, dt_s: float, time_constant_s: float,
    maximum_rate_rad_s: float,
) -> float:
    """Low-pass and rate-limit one wrapped pointing angle."""
    dt = positive(dt_s, "dt_s")
    time_constant = positive(time_constant_s, "time_constant_s")
    maximum_rate = positive(maximum_rate_rad_s, "maximum_rate_rad_s")
    error = (float(desired) - float(current) + math.pi) % (2.0 * math.pi) - math.pi
    alpha = 1.0 - math.exp(-dt / time_constant)
    filtered_desired = float(current) + alpha * error
    return limited_angle_step(current, filtered_desired, maximum_rate * dt)


def smooth_point(
    previous: list[float] | None, measurement: list[float], dt_s: float,
    time_constant_s: float,
) -> list[float]:
    """First-order smoothing for a 3D radar-predicted crossing point."""
    if len(measurement) != 3 or not all(math.isfinite(float(value)) for value in measurement):
        raise ValueError("measurement must be a finite 3D point")
    if previous is None:
        return [float(value) for value in measurement]
    if len(previous) != 3 or not all(math.isfinite(float(value)) for value in previous):
        raise ValueError("previous must be a finite 3D point")
    dt = positive(dt_s, "dt_s")
    time_constant = positive(time_constant_s, "time_constant_s")
    alpha = 1.0 - math.exp(-dt / time_constant)
    return [
        float(old) + alpha * (float(new) - float(old))
        for old, new in zip(previous, measurement)
    ]


def render_radar(
    width: int, height: int, radius_m: float, target_xy: list[float],
    pursuer_xy: list[float], estimate: dict[str, Any], time_s: float,
    separation_m: float, radar_active: bool, visual_track: bool, guidance_source: str,
    intercept_point: list[float] | None, phase: str = "standby",
    trajectory_history: list[dict[str, Any]] | None = None,
):
    import cv2
    import numpy as np

    image = np.full((height, width, 3), (18, 24, 30), dtype=np.uint8)
    center = (width // 2, height // 2)
    scale = min(width, height) * 0.43 / radius_m
    radius_px = round(radius_m * scale)
    cv2.circle(image, center, radius_px, (65, 95, 115), 2, cv2.LINE_AA)
    for fraction in (0.25, 0.5, 0.75):
        cv2.circle(image, center, round(radius_px * fraction), (38, 53, 63), 1, cv2.LINE_AA)

    def point(position):
        return (
            round(center[0] + float(position[0]) * scale),
            round(center[1] - float(position[1]) * scale),
        )

    # Nominal 3 km-offset fly-by route.
    route_y = point([0, target_xy[1]])[1]
    cv2.line(image, (center[0] - radius_px, route_y), (center[0] + radius_px, route_y),
             (55, 55, 85), 1, cv2.LINE_AA)
    if trajectory_history:
        previous = trajectory_history[0]
        for sample in trajectory_history[1:]:
            # Target history stays red; the pursuer path changes color when
            # control transitions from radar to the camera sub-phases.
            cv2.line(image, point(previous["target_xy"]), point(sample["target_xy"]),
                     (55, 65, 175), 2, cv2.LINE_AA)
            cv2.line(image, point(previous["pursuer_xy"]), point(sample["pursuer_xy"]),
                     PHASE_COLORS[sample["phase"]], 3, cv2.LINE_AA)
            previous = sample
    target_point, pursuer_point = point(target_xy), point(pursuer_xy)
    cv2.circle(image, target_point, 9, (60, 80, 255), -1, cv2.LINE_AA)
    cv2.circle(image, pursuer_point, 9, (255, 190, 55), -1, cv2.LINE_AA)
    cv2.line(image, pursuer_point, target_point, (75, 125, 145), 1, cv2.LINE_AA)
    if intercept_point is not None:
        intercept_pixel = point(intercept_point)
        cv2.drawMarker(image, intercept_pixel, (255, 80, 255), cv2.MARKER_DIAMOND,
                       22, 2, cv2.LINE_AA)
        cv2.line(image, pursuer_point, intercept_pixel, (140, 65, 140), 2, cv2.LINE_AA)
    if estimate["initialized"]:
        cv2.drawMarker(image, point([estimate["x_m"], estimate["y_m"]]), (70, 255, 120),
                       cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
    lines = [
        f"t={time_s:6.1f}s  phase={phase.upper()}  "
        f"radar={'TRACK' if radar_active else 'STANDBY'}  "
        f"visual={'TRACK' if visual_track else 'SEARCH'}  guidance={guidance_source.upper()}",
        f"target={math.hypot(*target_xy):7.1f}m from center  separation={separation_m:6.1f}m",
        "target=red  pursuer path: blue=radar yellow=candidate magenta=YOLO green=confirmed",
    ]
    for index, line in enumerate(lines):
        cv2.putText(image, line, (28, 38 + index * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.63, (225, 235, 240), 1, cv2.LINE_AA)
    return add_phase_overlay(image, phase)


def annotate_camera(frame, lines: list[str], boxes: list[dict[str, Any]], selected):
    import cv2

    output = draw_boxes(frame, boxes, selected)
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], 38 + 29 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.68, output, 0.32, 0, output)
    for index, line in enumerate(lines):
        cv2.putText(output, line, (20, 32 + 29 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.67, (240, 245, 245), 2 if index == 0 else 1, cv2.LINE_AA)
    return output


def run(config: dict[str, Any], output_dir: Path, model, class_id: int, timeout_s: float) -> dict[str, Any]:
    import cv2
    from gz.msgs10.contacts_pb2 import Contacts
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.transport13 import Node as GzNode
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=False)
    scenario, camera_config = config["intercept"], config["camera"]
    evaluation_only = bool(scenario.get("evaluation_only", False))
    maneuver = config["target_maneuver"]
    flight_path = config["target_flight_path"]
    detector, output_config = config["detector"], config["output"]
    handoff_mode = config["classification"]["handoff_mode"]
    world = build_intercept_world(output_dir / "world.sdf", config)
    (output_dir / "scenario.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output_dir / "world.json").write_text(json.dumps(world, indent=2) + "\n")
    sensor = world["sensors"]["tele_rgb"]
    physical_contact_config = config["physical_contact"]
    token = uuid.uuid4().hex
    partition = "shahed_intercept_" + token
    previous_partition = os.environ.get("GZ_PARTITION")
    os.environ["GZ_PARTITION"] = partition
    environment = dict(os.environ)
    processes: list[subprocess.Popen] = []
    client = None
    video = radar_video = None
    phase_camera_videos: dict[str, Video] = {}
    phase_topdown_videos: dict[str, Video] = {}
    phase_frame_counts = {phase: 0 for phase in DEBUG_PHASES}
    trajectory_history: list[dict[str, Any]] = []
    performance_samples: dict[str, list[float]] = {
        name: [] for name in (
            "gazebo_render_wait", "candidate_acquisition", "yolo_inference",
            "yolo_model",
            "tracking_guidance", "camera_annotation", "camera_video_write",
            "topdown_render", "topdown_video_write", "frame_total",
        )
    }
    images: deque[tuple[int, Any]] = deque(maxlen=1)
    image_lock = threading.Lock()
    image_sequence = 0
    contact_messages: deque[tuple[int, list[dict[str, Any]]]] = deque(maxlen=256)
    contact_lock = threading.Lock()
    contact_sequence = 0
    transport_node = GzNode()

    def image_callback(message: GzImage) -> None:
        nonlocal image_sequence
        with image_lock:
            image_sequence += 1
            images.append((image_sequence, message))

    def contact_callback(message: Contacts) -> None:
        nonlocal contact_sequence
        contacts = []
        for item in message.contact:
            contacts.append({
                "collision1": item.collision1.name,
                "collision2": item.collision2.name,
                "positions_m": [
                    [position.x, position.y, position.z] for position in item.position
                ],
                "depth_m": list(item.depth),
            })
        if contacts:
            with contact_lock:
                contact_sequence += 1
                contact_messages.append((contact_sequence, contacts))

    if not transport_node.subscribe(GzImage, sensor["image_topic"], image_callback):
        raise RuntimeError(f"could not subscribe to Gazebo image topic {sensor['image_topic']}")
    if (physical_contact_config["enabled"] and not transport_node.subscribe(
        Contacts, world["physical_contact_topic"], contact_callback
    )):
        raise RuntimeError(
            "could not subscribe to Gazebo physical contact topic "
            f"{world['physical_contact_topic']}"
        )
    tracker = ClassificationTracker(config["classification"], config["tracking"])
    acquisition = EarlyAcquisition(config["acquisition"])
    optical_flow_tracker = OpticalFlowPointTracker(
        win_size_px=int(config["tracking"].get("optical_flow_window_px", 31)),
        max_level=int(config["tracking"].get("optical_flow_max_level", 3)),
        max_error=float(config["tracking"].get("optical_flow_max_error", 50.0)),
        max_forward_backward_error_px=float(
            config["tracking"].get("optical_flow_max_fb_error_px", 3.0)
        ),
        max_missed_frames=int(
            config["tracking"].get("optical_flow_max_missed_frames", 3)
        ),
    )
    kalman = ConstantVelocityKalman3D(scenario["kalman_acceleration_std_mps2"])
    visual_kalman = ConstantVelocityKalman2D(
        config["tracking"]["visual_kalman_acceleration_std_px_s2"]
    )
    visual_world_kalman = ConstantVelocityKalman3D(
        config["tracking"]["visual_world_kalman_acceleration_std_mps2"]
    )
    rng = np.random.default_rng(int(scenario["random_seed"]))
    target_speed = scenario["target_speed_kmh"] / 3.6
    pursuer_max_speed = scenario["pursuer_max_speed_kmh"] / 3.6
    dt = 1.0 / scenario["control_rate_hz"]
    radar_period = 1.0 / scenario["radar_rate_hz"]
    inference_interval = max(1, round(scenario["control_rate_hz"] / detector["inference_fps"]))
    initial_x = float(world["initial_target_position_m"][0])
    target_y = scenario["closest_approach_m"]
    coordinated_position = [initial_x, target_y, scenario["altitude_m"]]
    target_heading = 0.0
    target_bank_deg = 0.0
    target_turn_radius_m = None
    pursuer = np.array([0.0, 0.0, scenario["altitude_m"]], dtype=np.float64)
    last_radar_time = -math.inf
    last_filter_time = None
    last_visual_filter_time = None
    last_visual_world_filter_time = None
    visual_kalman_updates = 0
    visual_world_kalman_updates = 0
    visual_reference_range_m = None
    visual_reference_bbox_width_px = None
    bearing_only_camera = (
        handoff_mode == "candidate"
        and bool(config["tracking"].get("candidate_bearing_only_guidance", True))
    )
    visual_candidate_id = None
    optical_flow_initialized_frame = None
    optical_flow_updates = 0
    optical_flow_failures = 0
    previous_bearing_time = None
    previous_bearing_yaw = None
    previous_bearing_elevation = None
    filtered_bearing_yaw_rate = 0.0
    filtered_bearing_elevation_rate = 0.0
    radar_intercept_point = None
    radar_intercept_time_s = None
    radar_intercept_updates = 0
    visual_intercept_point = None
    visual_intercept_time_s = None
    flight_heading = 0.0
    flight_climb_angle = 0.0
    terminal_course_locked = False
    entered = False
    launched = False
    events: dict[str, Any] = {
        "radar_entry": None, "launch": None, "radar_intercept": None,
        "camera_handoff": None, "first_visual_detection": None,
        "confirmed_visual_track": None, "radar_fallbacks": [],
        "proximity_threshold": None, "physical_contact": None,
        "collision": None,
        "miss_abort": None,
    }
    frames = detections = 0
    minimum_separation = math.inf
    miss_monitor = MissAbortMonitor(
        scenario["miss_abort_arm_distance_m"],
        scenario["miss_abort_growth_m"],
        scenario["miss_abort_consecutive_frames"],
    )
    reason = "unknown"
    last_image_sequence = 0
    last_contact_sequence = 0
    previous_target_position = None
    previous_pursuer_position = None
    started_wall = time.monotonic()
    loop_wall_started = None
    loop_wall_finished = None
    last_sim_time = 0.0
    final_radar = None
    target_roll = math.radians(float(config["target"]["roll_deg"]))
    target_pitch = math.radians(float(config["target"]["pitch_deg"]))
    target_yaw = math.radians(float(config["target"]["yaw_deg"]))
    guidance_source = "standby"
    camera_yaw = 0.0
    camera_pitch = 0.0
    camera_handoff_count = 0
    candidate_handoff_streak = 0
    track: dict[str, Any] = {
        "classification_hit": False, "classification_hits_in_window": 0,
        "classification_stable": False, "track_active": False,
        "track_confirmed": False, "track_stable": False,
        "track_age_frames": 0, "track_missed_frames": 0,
        "track_measurement_source": None, "track_bbox_xyxy": None,
        "track_center_xy": None, "track_velocity_xy_px_frame": [0.0, 0.0],
    }

    def service(endpoint: str, kind: str, request: str) -> None:
        if client is None:
            raise RuntimeError("Gazebo service helper is unavailable")
        client.call(endpoint, kind, request)

    def decode_image(message: GzImage):
        channels_by_format = {3: (3, cv2.COLOR_RGB2BGR), 4: (4, cv2.COLOR_RGBA2BGR),
                              5: (4, cv2.COLOR_BGRA2BGR), 8: (3, None)}
        if message.pixel_format_type not in channels_by_format:
            raise RuntimeError(f"unsupported Gazebo pixel format {message.pixel_format_type}")
        channels, conversion = channels_by_format[message.pixel_format_type]
        expected_row = int(message.width) * channels
        if int(message.step) < expected_row:
            raise RuntimeError(
                f"invalid Gazebo image step {message.step} for {message.width}x{channels}"
            )
        raw = np.frombuffer(message.data, dtype=np.uint8)
        required = int(message.height) * int(message.step)
        if raw.size < required:
            raise RuntimeError(f"short Gazebo image: received {raw.size}, expected {required} bytes")
        pixels = raw[:required].reshape(int(message.height), int(message.step))[:, :expected_row]
        pixels = pixels.reshape(int(message.height), int(message.width), channels)
        return pixels.copy() if conversion is None else cv2.cvtColor(pixels, conversion)

    def fresh_image(after_sequence: int):
        deadline = time.monotonic() + min(30.0, timeout_s)
        next_retry = time.monotonic() + 2.0
        retry_count = 0
        while time.monotonic() < deadline:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError("Gazebo exited; see gazebo.log")
            with image_lock:
                latest = images[-1] if images and images[-1][0] > after_sequence else None
                if latest is not None:
                    images.clear()
            if latest is not None:
                sequence, message = latest
                return sequence, decode_image(message)
            # The world is paused after each deterministic step. If a camera
            # update lands exactly between sensor periods, advance one extra
            # control interval instead of waiting forever in a paused world.
            if time.monotonic() >= next_retry and retry_count < 4:
                service("control", "WorldControl",
                        f"pause: true, multi_step: {max(1, round(dt / 0.001))}")
                retry_count += 1
                next_retry = time.monotonic() + 2.0
            time.sleep(0.002)
        raise RuntimeError("RGB camera timed out; see gazebo.log")

    try:
        with (output_dir / "gazebo.log").open("w", encoding="utf-8") as gazebo_log, (
            output_dir / "frames.jsonl"
        ).open("w", encoding="utf-8") as records:
            try:
                subprocess.run(["bash", str(ROOT / "scripts/build_gazebo_service_client.sh")],
                               check=True)
                client = GazeboServiceClient(ROOT / ".cache/bin/gazebo_service_client",
                                              environment, gazebo_log)
                gz_command = ["gz", "sim", "-s"]
                if sys.platform != "darwin":
                    gz_command.append("--headless-rendering")
                gz_command.append(str(output_dir / "world.sdf"))
                processes.append(subprocess.Popen(gz_command, env=environment, stdout=gazebo_log,
                                                   stderr=gazebo_log, start_new_session=True))
                deadline = time.monotonic() + min(timeout_s, 120.0)
                required_service = f"/world/{WORLD_NAME}/set_pose"
                while required_service not in client.services():
                    if time.monotonic() >= deadline or any(p.poll() is not None for p in processes):
                        raise RuntimeError("Gazebo startup failed; see gazebo.log")
                    time.sleep(0.1)
                service("control", "WorldControl", "pause: false")
                while True:
                    with image_lock:
                        initialized = bool(images)
                    if initialized:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("RGB camera did not initialize")
                    if any(p.poll() is not None for p in processes):
                        raise RuntimeError("Gazebo exited during camera initialization; see gazebo.log")
                    time.sleep(0.01)
                service("control", "WorldControl", "pause: true")
                with image_lock:
                    last_image_sequence = images[-1][0]
                    images.clear()
                video = Video(output_dir / "intercept_rgb.mp4", output_config["video_fps"],
                              (camera_config["width"], camera_config["height"]))
                radar_video = Video(output_dir / "radar_topdown.mp4", output_config["video_fps"],
                                    (output_config["radar_width"], output_config["radar_height"]))
                videos_dir = output_dir / "videos"
                (videos_dir / "camera").mkdir(parents=True)
                (videos_dir / "topdown").mkdir(parents=True)
                steps = math.ceil(scenario["maximum_sim_time_s"] / dt)
                loop_wall_started = time.monotonic()
                for step in range(steps + 1):
                    if time.monotonic() - started_wall > timeout_s:
                        reason = "wall_timeout"
                        break
                    sim_time = step * dt
                    last_sim_time = sim_time
                    if flight_path["mode"] == "coordinated_turns":
                        if step == 0:
                            speed_offset, _acceleration, _integral = _held_maneuver_state(
                                sim_time, maneuver["speed_change_interval_s"],
                                maneuver["transition_duration_s"],
                                maneuver["speed_variation_kmh"] / 3.6,
                                maneuver["random_seed"], 1,
                            )
                            altitude_offset, vertical_velocity, _altitude_integral = (
                                _held_maneuver_state(
                                    sim_time, maneuver["altitude_change_interval_s"],
                                    maneuver["transition_duration_s"],
                                    maneuver["altitude_amplitude_m"],
                                    maneuver["random_seed"], 3,
                                )
                            )
                            coordinated_position[2] = scenario["altitude_m"] + altitude_offset
                            target_speed_instant = target_speed + speed_offset
                            target_bank_deg = scheduled_bank_deg(sim_time, flight_path)
                            target_velocity_values = [
                                target_speed_instant, 0.0, vertical_velocity
                            ]
                            target_values = coordinated_position
                            target_turn_radius_m = None
                        else:
                            (
                                coordinated_position, target_velocity_values,
                                target_speed_instant, target_heading,
                                target_bank_deg, target_turn_radius_m,
                            ) = coordinated_target_step(
                                coordinated_position, target_heading,
                                scenario["altitude_m"], target_speed,
                                sim_time, dt, maneuver, flight_path,
                            )
                            target_values = coordinated_position
                    else:
                        target_values, target_velocity_values, target_speed_instant = (
                            maneuvering_target_state(
                                initial_x, target_y, scenario["altitude_m"], target_speed,
                                sim_time, maneuver,
                            )
                        )
                        target_heading = math.atan2(
                            target_velocity_values[1], target_velocity_values[0]
                        )
                        target_bank_deg = 0.0
                        target_turn_radius_m = None
                    target = np.asarray(target_values, dtype=np.float64)
                    target_velocity = np.asarray(target_velocity_values, dtype=np.float64)
                    target_pose_roll = target_roll + math.radians(target_bank_deg)
                    target_pose_pitch = target_pitch
                    target_pose_yaw = target_yaw + (
                        target_heading if flight_path["align_yaw_to_velocity"] else 0.0
                    )
                    center_range = float(np.linalg.norm(target[:2]))
                    inside = center_range <= scenario["radar_radius_m"]
                    if inside and not entered:
                        entered = True
                        guidance_source = "radar"
                        events["radar_entry"] = {
                            "time_s": sim_time, "target_position_m": target.tolist(),
                            "center_range_m": center_range,
                        }
                        print(f"[INTERCEPT] radar_entry t={sim_time:.2f}s range={center_range:.1f}m",
                              flush=True)
                        if scenario["launch_trigger"] == "radar_entry":
                            launched = True
                            events["launch"] = {
                                "time_s": sim_time, "trigger": "radar_entry",
                                "target_position_m": target.tolist(),
                                "pursuer_position_m": pursuer.tolist(),
                            }
                            print("[INTERCEPT] launch trigger=radar_entry", flush=True)
                    if (
                        entered and not launched
                        and scenario["launch_trigger"] == "after_target_x"
                        and target[0] >= scenario["launch_after_target_x_m"]
                    ):
                        launched = True
                        events["launch"] = {
                            "time_s": sim_time, "trigger": "after_target_x",
                            "threshold_x_m": scenario["launch_after_target_x_m"],
                            "target_position_m": target.tolist(),
                            "pursuer_position_m": pursuer.tolist(),
                        }
                        print(
                            f"[INTERCEPT] launch trigger=after_target_x "
                            f"target_x={target[0]:.1f}m",
                            flush=True,
                        )
                    if entered and not inside and target[0] > 0:
                        reason = "target_left_radar_radius"
                        break

                    radar_measurement = None
                    if (guidance_source != "camera" and kalman.initialized
                            and last_filter_time is not None):
                        elapsed_filter = sim_time - last_filter_time
                        if elapsed_filter > 1e-9:
                            kalman.predict(elapsed_filter)
                            last_filter_time = sim_time
                    if (guidance_source == "camera" and not bearing_only_camera
                            and visual_world_kalman.initialized
                            and last_visual_world_filter_time is not None):
                        elapsed_visual_world = sim_time - last_visual_world_filter_time
                        if elapsed_visual_world > 1e-9:
                            visual_world_kalman.predict(elapsed_visual_world)
                            last_visual_world_filter_time = sim_time
                    # Radar/Kalman is only the acquisition navigator. It is
                    # frozen as soon as semantic vision takes ownership.
                    if (guidance_source != "camera" and inside
                            and sim_time - last_radar_time + 1e-9 >= radar_period):
                        radar_measurement = target + rng.normal(
                            0.0, scenario["radar_position_noise_std_m"], size=3
                        )
                        if not kalman.initialized:
                            # Only nominal along-track speed is known a priori;
                            # lateral and vertical motion must be learned from radar.
                            kalman.initialize(
                                radar_measurement.tolist(), [target_speed, 0.0, 0.0],
                                scenario["radar_position_noise_std_m"], 20.0,
                            )
                            last_filter_time = sim_time
                        else:
                            kalman.update(radar_measurement.tolist(),
                                          scenario["radar_position_noise_std_m"])
                        last_radar_time = sim_time

                    estimate = kalman.snapshot()
                    course_rate_limit = math.radians(
                        config["tracking"]["maximum_navigation_turn_rate_deg_s"]
                    )
                    if guidance_source == "radar" and estimate["initialized"]:
                        raw_intercept_time_s, raw_intercept_point = (
                            predict_bounded_intercept_point(
                                pursuer.tolist(),
                                [estimate["x_m"], estimate["y_m"], estimate["z_m"]],
                                [estimate["vx_mps"], estimate["vy_mps"],
                                 estimate["vz_mps"]],
                                pursuer_max_speed,
                                config["tracking"]["maneuver_prediction_horizon_s"],
                            )
                        )
                        radar_intercept_point = smooth_point(
                            radar_intercept_point,
                            raw_intercept_point,
                            dt,
                            config["tracking"][
                                "radar_intercept_smoothing_time_constant_s"
                            ],
                        )
                        radar_intercept_time_s = math.dist(
                            pursuer.tolist(), radar_intercept_point
                        ) / pursuer_max_speed
                        intercept_delta = np.asarray(radar_intercept_point) - pursuer
                        desired_heading = math.atan2(intercept_delta[1], intercept_delta[0])
                        desired_climb = math.atan2(
                            intercept_delta[2], np.linalg.norm(intercept_delta[:2])
                        )
                        if radar_intercept_updates == 0:
                            flight_heading = desired_heading
                            flight_climb_angle = desired_climb
                        else:
                            flight_heading = limited_angle_step(
                                flight_heading, desired_heading, course_rate_limit * dt
                            )
                            flight_climb_angle += max(
                                -course_rate_limit * dt,
                                min(course_rate_limit * dt,
                                    desired_climb - flight_climb_angle),
                            )
                        radar_intercept_updates += 1
                        if events["radar_intercept"] is None:
                            events["radar_intercept"] = {
                                "time_s": sim_time,
                                "time_to_intercept_s": radar_intercept_time_s,
                                "point_m": radar_intercept_point,
                                "flight_heading_deg": math.degrees(flight_heading),
                                "flight_climb_deg": math.degrees(flight_climb_angle),
                                "forecast_velocity_mps": [
                                    estimate["vx_mps"], estimate["vy_mps"],
                                    estimate["vz_mps"],
                                ],
                            }
                            print(
                                f"[INTERCEPT] predicted_crossing_3d t={sim_time:.2f}s "
                                f"eta={radar_intercept_time_s:.2f}s "
                                f"point=({radar_intercept_point[0]:.1f},"
                                f"{radar_intercept_point[1]:.1f},"
                                f"{radar_intercept_point[2]:.1f})",
                                flush=True,
                            )
                    elif (guidance_source == "camera" and not bearing_only_camera
                          and visual_world_kalman.initialized):
                        visual_world_estimate = visual_world_kalman.snapshot()
                        visual_intercept_time_s, visual_intercept_point = (
                            predict_bounded_intercept_point(
                                pursuer.tolist(),
                                [visual_world_estimate["x_m"], visual_world_estimate["y_m"],
                                 visual_world_estimate["z_m"]],
                                [visual_world_estimate["vx_mps"],
                                 visual_world_estimate["vy_mps"],
                                 visual_world_estimate["vz_mps"]],
                                pursuer_max_speed,
                                config["tracking"]["maneuver_prediction_horizon_s"],
                            )
                        )
                        visual_delta = np.asarray(visual_intercept_point) - pursuer
                        desired_heading = math.atan2(visual_delta[1], visual_delta[0])
                        desired_climb = math.atan2(
                            visual_delta[2], np.linalg.norm(visual_delta[:2])
                        )
                        if not terminal_course_locked:
                            flight_heading = limited_angle_step(
                                flight_heading, desired_heading, course_rate_limit * dt
                            )
                            flight_climb_angle += max(
                                -course_rate_limit * dt,
                                min(course_rate_limit * dt,
                                    desired_climb - flight_climb_angle),
                            )
                    climb_limit = math.radians(30.0)
                    flight_climb_angle = max(
                        -climb_limit, min(climb_limit, flight_climb_angle)
                    )
                    pursuer_speed = 0.0
                    if (entered and launched and guidance_source == "camera"
                            and not evaluation_only):
                        # This course is produced only by the propagated visual
                        # 3D track and its continuously recomputed lead point.
                        direction = np.array(
                            [
                                math.cos(flight_climb_angle) * math.cos(flight_heading),
                                math.cos(flight_climb_angle) * math.sin(flight_heading),
                                math.sin(flight_climb_angle),
                            ],
                            dtype=np.float64,
                        )
                        pursuer = pursuer + direction * pursuer_max_speed * dt
                        pursuer_speed = pursuer_max_speed
                    elif (entered and launched and radar_intercept_point is not None
                          and not evaluation_only):
                        direction = np.array(
                            [
                                math.cos(flight_climb_angle) * math.cos(flight_heading),
                                math.cos(flight_climb_angle) * math.sin(flight_heading),
                                math.sin(flight_climb_angle),
                            ],
                            dtype=np.float64,
                        )
                        pursuer = pursuer + direction * pursuer_max_speed * dt
                        pursuer_speed = pursuer_max_speed
                        camera_delta = np.array(
                            [estimate["x_m"], estimate["y_m"], estimate["z_m"]]
                        ) - pursuer
                        desired_camera_yaw = math.atan2(
                            camera_delta[1], camera_delta[0]
                        )
                        desired_camera_pitch = -math.atan2(
                            camera_delta[2], np.linalg.norm(camera_delta[:2])
                        )
                        gimbal_time_constant = config["tracking"][
                            "radar_gimbal_smoothing_time_constant_s"
                        ]
                        gimbal_rate = math.radians(
                            config["tracking"]["radar_gimbal_max_rate_deg_s"]
                        )
                        camera_yaw = smooth_angle_step(
                            camera_yaw, desired_camera_yaw, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                        camera_pitch = smooth_angle_step(
                            camera_pitch, desired_camera_pitch, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                    elif (entered and not launched and radar_intercept_point is not None
                          and not evaluation_only):
                        # Rear-aspect tests keep the pursuer at the radar site
                        # until the target has passed, while radar/camera
                        # acquisition continues normally.
                        camera_delta = np.array(
                            [estimate["x_m"], estimate["y_m"], estimate["z_m"]]
                        ) - pursuer
                        desired_camera_yaw = math.atan2(camera_delta[1], camera_delta[0])
                        desired_camera_pitch = -math.atan2(
                            camera_delta[2], np.linalg.norm(camera_delta[:2])
                        )
                        gimbal_time_constant = config["tracking"][
                            "radar_gimbal_smoothing_time_constant_s"
                        ]
                        gimbal_rate = math.radians(
                            config["tracking"]["radar_gimbal_max_rate_deg_s"]
                        )
                        camera_yaw = smooth_angle_step(
                            camera_yaw, desired_camera_yaw, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                        camera_pitch = smooth_angle_step(
                            camera_pitch, desired_camera_pitch, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                    elif (evaluation_only and entered and guidance_source != "camera"
                          and estimate["initialized"]):
                        camera_delta = np.array(
                            [estimate["x_m"], estimate["y_m"], estimate["z_m"]]
                        ) - pursuer
                        desired_camera_yaw = math.atan2(
                            camera_delta[1], camera_delta[0]
                        )
                        desired_camera_pitch = -math.atan2(
                            camera_delta[2], np.linalg.norm(camera_delta[:2])
                        )
                        gimbal_time_constant = config["tracking"][
                            "radar_gimbal_smoothing_time_constant_s"
                        ]
                        gimbal_rate = math.radians(
                            config["tracking"]["radar_gimbal_max_rate_deg_s"]
                        )
                        camera_yaw = smooth_angle_step(
                            camera_yaw, desired_camera_yaw, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                        camera_pitch = smooth_angle_step(
                            camera_pitch, desired_camera_pitch, dt,
                            gimbal_time_constant, gimbal_rate,
                        )
                    elif not evaluation_only:
                        camera_yaw = 0.0

                    separation = float(np.linalg.norm(target - pursuer))
                    minimum_separation = min(minimum_separation, separation)
                    proximity_this_frame = (
                        not evaluation_only
                        and separation <= scenario["collision_distance_m"]
                    )
                    swept_contact = {"contact": False, "fraction": None}
                    if (
                        not evaluation_only
                        and physical_contact_config["enabled"]
                        and physical_contact_config["continuous_detection"]
                        and previous_target_position is not None
                        and previous_pursuer_position is not None
                    ):
                        swept_contact = swept_sphere_box_contact(
                            previous_pursuer_position, pursuer.tolist(),
                            previous_target_position, target.tolist(),
                            physical_contact_config["target_box_size_m"],
                            physical_contact_config["pursuer_radius_m"],
                            [target_pose_roll, target_pose_pitch, target_pose_yaw],
                        )

                    frame_wall_started = time.perf_counter()
                    gazebo_stage_started = frame_wall_started
                    render_camera_yaw = camera_yaw
                    render_camera_pitch = camera_pitch
                    service("set_pose", "Pose", pose_request(
                        world["target_model_name"], target[0], target[1], target[2],
                        target_pose_roll, target_pose_pitch, target_pose_yaw,
                    ))
                    service("set_pose", "Pose", pose_request(
                        world["observer_model_name"], pursuer[0], pursuer[1],
                        pursuer[2], 0.0, render_camera_pitch, render_camera_yaw,
                    ))
                    service("control", "WorldControl",
                            f"pause: true, multi_step: {max(1, round(dt / 0.001))}")
                    last_image_sequence, frame = fresh_image(last_image_sequence)
                    gazebo_contacts = []
                    with contact_lock:
                        new_contact_messages = [
                            item for sequence, item in contact_messages
                            if sequence > last_contact_sequence
                        ]
                        if contact_messages:
                            last_contact_sequence = contact_messages[-1][0]
                    for message_contacts in new_contact_messages:
                        gazebo_contacts.extend(message_contacts)
                    frame_performance_ms: dict[str, float | None] = {
                        "gazebo_render_wait": (
                            time.perf_counter() - gazebo_stage_started
                        ) * 1000.0,
                    }
                    gazebo_contact_this_frame = bool(gazebo_contacts)
                    swept_contact_this_frame = bool(swept_contact["contact"])
                    physical_contact_this_frame = (
                        not evaluation_only
                        and physical_contact_config["enabled"]
                        and (gazebo_contact_this_frame or swept_contact_this_frame)
                    )
                    collision_this_frame = (
                        physical_contact_this_frame
                        if physical_contact_config["enabled"]
                        else proximity_this_frame
                    )
                    miss_abort_this_frame = (
                        not evaluation_only and launched and not collision_this_frame
                        and miss_monitor.update(separation)
                    )
                    if proximity_this_frame and events["proximity_threshold"] is None:
                        events["proximity_threshold"] = {
                            "time_s": sim_time, "separation_m": separation,
                            "frame": frames,
                            "threshold_m": scenario["collision_distance_m"],
                        }
                    if physical_contact_this_frame and events["physical_contact"] is None:
                        sources = []
                        if gazebo_contact_this_frame:
                            sources.append("gazebo_contact_sensor")
                        if swept_contact_this_frame:
                            sources.append("continuous_collider_sweep")
                        physical_event = {
                            "time_s": sim_time, "separation_m": separation,
                            "frame": frames, "sources": sources,
                            "target_position_m": target.tolist(),
                            "pursuer_position_m": pursuer.tolist(),
                            "gazebo_contact_count": len(gazebo_contacts),
                            # A 1000 Hz sensor can report the same overlap for
                            # every physics step in one 30 Hz control frame.
                            # Keep representative samples without bloating JSON.
                            "gazebo_contacts": gazebo_contacts[:4],
                            "swept_contact": swept_contact,
                        }
                        events["physical_contact"] = physical_event
                        events["collision"] = physical_event
                    elif collision_this_frame and events["collision"] is None:
                        # Legacy behavior is retained only if physical contact
                        # sensing is explicitly disabled in configuration.
                        events["collision"] = {
                            "time_s": sim_time, "separation_m": separation,
                            "frame": frames, "sources": ["proximity_threshold"],
                            "target_position_m": target.tolist(),
                            "pursuer_position_m": pursuer.tolist(),
                        }
                    if miss_abort_this_frame and events["miss_abort"] is None:
                        events["miss_abort"] = {
                            "time_s": sim_time, "separation_m": separation,
                            "minimum_separation_m": minimum_separation,
                            "frame": frames,
                            "opening_frames": miss_monitor.opening_frames,
                            "target_position_m": target.tolist(),
                            "pursuer_position_m": pursuer.tolist(),
                        }
                    acquisition_enabled = (
                        inside
                        and not (
                            guidance_source == "camera"
                            and handoff_mode != "candidate"
                            and bool(config["acquisition"].get(
                                "disable_after_camera_handoff", False
                            ))
                        )
                    )
                    acquisition_started = time.perf_counter()
                    candidate = (
                        acquisition.update(frame, frames)
                        if acquisition_enabled else None
                    )
                    frame_performance_ms["candidate_acquisition"] = (
                        time.perf_counter() - acquisition_started
                    ) * 1000.0
                    if guidance_source == "radar":
                        candidate_handoff_streak = (
                            candidate_handoff_streak + 1
                            if candidate is not None
                            and candidate.confirmed
                            and candidate.blob_area_px >= config["classification"][
                                "candidate_handoff_min_area_px"
                            ]
                            else 0
                        )
                    boxes: list[dict[str, Any]] = []
                    selected = None
                    inference_ms = None
                    inference_roi_mode = "center_square"
                    active_inference_size = (
                        detector["tracking_inference_size"]
                        if guidance_source == "camera"
                        else detector["acquisition_inference_size"]
                    )
                    active_roi_size = (
                        detector["tracking_roi_size_px"]
                        if guidance_source == "camera"
                        else detector["acquisition_roi_size_px"]
                    )
                    inference_attempted = inside and frames % inference_interval == 0
                    inference_stage_started = time.perf_counter()
                    if inference_attempted:
                        # While radar owns guidance, its predicted line of sight
                        # keeps the target at image center. A point candidate is
                        # not trusted to redirect semantic classification.
                        # Radar first centers the target; after handoff the
                        # optical controller keeps it centered. Never let an
                        # unclassified motion blob redirect the semantic ROI.
                        terminal_full_frame = False
                        if guidance_source == "camera" and visual_world_kalman.initialized:
                            visual_world_for_roi = visual_world_kalman.snapshot()
                            estimated_visual_range = math.dist(
                                pursuer.tolist(),
                                [visual_world_for_roi["x_m"], visual_world_for_roi["y_m"],
                                 visual_world_for_roi["z_m"]],
                            )
                            terminal_full_frame = estimated_visual_range <= config["tracking"][
                                "terminal_full_frame_range_m"
                            ]
                        if terminal_full_frame:
                            roi, origin = frame, (0, 0)
                            inference_roi_mode = "full_frame_terminal"
                        else:
                            roi, origin = center_roi(frame, active_roi_size)
                        inference_start = time.perf_counter()
                        prediction = model.predict(
                            source=roi, imgsz=active_inference_size,
                            conf=detector["confidence_threshold"], iou=detector["iou_threshold"],
                            classes=[class_id], device=str(detector["device"]), verbose=False,
                        )[0]
                        inference_ms = (time.perf_counter() - inference_start) * 1000.0
                        if prediction.boxes is not None:
                            for xyxy, confidence in zip(prediction.boxes.xyxy.tolist(),
                                                        prediction.boxes.conf.tolist()):
                                translated = [xyxy[0] + origin[0], xyxy[1] + origin[1],
                                              xyxy[2] + origin[0], xyxy[3] + origin[1]]
                                boxes.append({"xyxy": translated, "confidence": float(confidence),
                                              "class_id": class_id,
                                              "class_name": str(model.names[class_id])})
                        if boxes:
                            selected = max(boxes, key=lambda item: item["confidence"])
                            detections += 1
                    frame_performance_ms["yolo_inference"] = (
                        (time.perf_counter() - inference_stage_started) * 1000.0
                        if inference_attempted else None
                    )
                    frame_performance_ms["yolo_model"] = inference_ms
                    tracking_stage_started = time.perf_counter()
                    if inference_attempted:
                        track = tracker.update(candidate, None if selected is None else selected["xyxy"])
                    if camera_handoff_ready(
                        guidance_source,
                        track,
                        candidate,
                        handoff_mode,
                        config["classification"]["candidate_handoff_min_area_px"],
                        config["classification"][
                            "candidate_handoff_requires_confirmation"
                        ],
                        candidate_handoff_streak,
                        config["classification"]["candidate_handoff_stable_frames"],
                    ):
                        # The semantic handoff is deliberately latched. From
                        # here on only YOLO measurements and visual-Kalman
                        # predictions may change the navigation bearing.
                        guidance_source = "camera"
                        camera_handoff_count += 1
                        radar_state_at_handoff = kalman.snapshot()
                        visual_world_kalman.initialize(
                            [radar_state_at_handoff["x_m"], radar_state_at_handoff["y_m"],
                             radar_state_at_handoff["z_m"]],
                            [radar_state_at_handoff["vx_mps"], radar_state_at_handoff["vy_mps"],
                             radar_state_at_handoff["vz_mps"]],
                            scenario["radar_position_noise_std_m"], 20.0,
                        )
                        last_visual_world_filter_time = sim_time
                        visual_reference_range_m = math.dist(
                            pursuer.tolist(),
                            [radar_state_at_handoff["x_m"], radar_state_at_handoff["y_m"],
                             radar_state_at_handoff["z_m"]],
                        )
                        handoff_box = (
                            selected["xyxy"]
                            if selected is not None else candidate.bbox_xyxy
                        )
                        if bearing_only_camera:
                            handoff_center = [
                                (handoff_box[0] + handoff_box[2]) / 2.0,
                                (handoff_box[1] + handoff_box[3]) / 2.0,
                            ]
                            optical_flow_tracker.initialize(frame, handoff_center)
                            optical_flow_initialized_frame = frames
                            visual_candidate_id = (
                                candidate.candidate_id if candidate is not None else None
                            )
                        visual_reference_bbox_width_px = max(
                            1.0, handoff_box[2] - handoff_box[0]
                        )
                        handoff = {
                            "time_s": sim_time, "separation_m": separation,
                            "center_range_m": center_range, "frame": frames,
                            "mode": handoff_mode,
                            "measurement_source": (
                                "yolo" if selected is not None else "candidate"
                            ),
                            "candidate_blob_area_px": (
                                candidate.blob_area_px if candidate is not None else None
                            ),
                            "candidate_confirmed": (
                                candidate.confirmed if candidate is not None else None
                            ),
                            "candidate_stable_frames": candidate_handoff_streak,
                            "classification_label": (
                                selected["class_name"] if selected is not None else None
                            ),
                            "confidence": (
                                selected["confidence"] if selected is not None
                                else candidate.score
                            ),
                            "classification_hits_in_window": track[
                                "classification_hits_in_window"
                            ],
                            "radar_seed_state": radar_state_at_handoff,
                            "reference_bbox_width_px": visual_reference_bbox_width_px,
                            "reference_range_m": visual_reference_range_m,
                        }
                        if events["camera_handoff"] is None:
                            events["camera_handoff"] = handoff
                        print(
                            f"[INTERCEPT] camera_handoff t={sim_time:.2f}s "
                            f"separation={separation:.1f}m mode={handoff_mode} "
                            f"source={handoff['measurement_source']} "
                            f"confidence={handoff['confidence']:.3f}",
                            flush=True,
                        )

                    optical_flow_measurement = None
                    associated_candidate = (
                        candidate is not None
                        and (
                            visual_candidate_id is None
                            or candidate.candidate_id == visual_candidate_id
                        )
                    )
                    if (guidance_source == "camera" and bearing_only_camera
                            and optical_flow_tracker.initialized
                            and optical_flow_initialized_frame != frames):
                        optical_flow_measurement = optical_flow_tracker.update(frame)
                        if optical_flow_measurement is None:
                            optical_flow_failures += 1
                        else:
                            optical_flow_updates += 1
                    if (guidance_source == "camera" and bearing_only_camera
                            and optical_flow_measurement is None
                            and associated_candidate):
                        optical_flow_tracker.initialize(frame, candidate.center_xy)
                        optical_flow_initialized_frame = frames
                    visual_center = None
                    visual_box = None
                    if selected is not None:
                        box = selected["xyxy"]
                        visual_box = box
                        visual_center = [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
                        if bearing_only_camera and guidance_source == "camera":
                            optical_flow_tracker.initialize(frame, visual_center)
                            optical_flow_initialized_frame = frames
                    elif optical_flow_measurement is not None:
                        visual_center = optical_flow_measurement["center_xy"]
                    elif (
                        guidance_source == "camera"
                        and handoff_mode == "candidate"
                        and associated_candidate
                    ):
                        visual_box = candidate.bbox_xyxy
                        visual_center = list(candidate.center_xy)
                    visual_world_measurement = None
                    visual_bbox_range_m = None
                    if (guidance_source == "camera" and not bearing_only_camera
                            and visual_center is not None
                            and visual_world_kalman.initialized
                            and visual_reference_range_m is not None
                            and visual_reference_bbox_width_px is not None):
                        bbox_width = max(1.0, visual_box[2] - visual_box[0])
                        raw_bbox_range = (
                            visual_reference_range_m
                            * visual_reference_bbox_width_px / bbox_width
                        )
                        predicted_world = visual_world_kalman.snapshot()
                        predicted_range = math.dist(
                            pursuer.tolist(),
                            [predicted_world["x_m"], predicted_world["y_m"],
                             predicted_world["z_m"]],
                        )
                        visual_bbox_range_m = max(
                            1.0, min(1.5 * predicted_range,
                                     max(0.5 * predicted_range, raw_bbox_range))
                        )
                        world_ray = camera_detection_world_ray(
                            visual_center[0], visual_center[1], frame.shape[1], frame.shape[0],
                            float(sensor["focal_length_px"]),
                            render_camera_yaw, render_camera_pitch,
                        )
                        visual_world_measurement = (
                            pursuer + np.asarray(world_ray) * visual_bbox_range_m
                        )
                        visual_position_noise = max(
                            config["tracking"]["visual_min_position_noise_m"],
                            config["tracking"]["visual_range_fraction_noise"]
                            * visual_bbox_range_m,
                        )
                        visual_world_kalman.update(
                            visual_world_measurement.tolist(), visual_position_noise
                        )
                        visual_world_kalman_updates += 1
                    bearing_rate_available = False
                    bearing_yaw = None
                    bearing_elevation = None
                    if (guidance_source == "camera" and bearing_only_camera
                            and visual_center is not None):
                        bearing_ray = camera_detection_world_ray(
                            visual_center[0], visual_center[1],
                            frame.shape[1], frame.shape[0],
                            float(sensor["focal_length_px"]),
                            render_camera_yaw, render_camera_pitch,
                        )
                        bearing_yaw = math.atan2(bearing_ray[1], bearing_ray[0])
                        bearing_elevation = math.atan2(
                            bearing_ray[2], math.hypot(bearing_ray[0], bearing_ray[1])
                        )
                        if (previous_bearing_time is not None
                                and sim_time > previous_bearing_time):
                            bearing_dt = sim_time - previous_bearing_time
                            raw_yaw_rate = (
                                (bearing_yaw - previous_bearing_yaw + math.pi)
                                % (2.0 * math.pi) - math.pi
                            ) / bearing_dt
                            raw_elevation_rate = (
                                bearing_elevation - previous_bearing_elevation
                            ) / bearing_dt
                            bearing_alpha = float(config["tracking"].get(
                                "bearing_rate_filter_alpha", 0.35
                            ))
                            filtered_bearing_yaw_rate = (
                                bearing_alpha * raw_yaw_rate
                                + (1.0 - bearing_alpha) * filtered_bearing_yaw_rate
                            )
                            filtered_bearing_elevation_rate = (
                                bearing_alpha * raw_elevation_rate
                                + (1.0 - bearing_alpha)
                                * filtered_bearing_elevation_rate
                            )
                            bearing_rate_available = True
                        previous_bearing_time = sim_time
                        previous_bearing_yaw = bearing_yaw
                        previous_bearing_elevation = bearing_elevation
                    optical_correction = None
                    optical_pitch_delta = None
                    visual_los_rate = None
                    vertical_los_rate = None
                    navigation_turn_rate = 0.0
                    navigation_climb_rate = 0.0
                    visual_filter_state = {
                        "initialized": visual_kalman.initialized,
                        "x_px": None, "y_px": None,
                        "vx_px_s": None, "vy_px_s": None,
                        "measurement_used": False,
                    }
                    if guidance_source == "camera":
                        if not visual_kalman.initialized and visual_center is not None:
                            velocity_per_update = (
                                candidate.velocity_xy_px_frame
                                if bearing_only_camera and associated_candidate
                                else track["track_velocity_xy_px_frame"]
                            )
                            velocity_rate_hz = (
                                camera_config["fps"]
                                if bearing_only_camera else detector["inference_fps"]
                            )
                            visual_kalman.initialize(
                                visual_center,
                                [
                                    velocity_per_update[0] * velocity_rate_hz,
                                    velocity_per_update[1] * velocity_rate_hz,
                                ],
                                config["tracking"]["visual_kalman_measurement_noise_std_px"],
                                100.0,
                            )
                            last_visual_filter_time = sim_time
                            visual_kalman_updates += 1
                        elif visual_kalman.initialized:
                            elapsed_visual = sim_time - float(last_visual_filter_time)
                            if elapsed_visual > 1e-9:
                                visual_kalman.predict(elapsed_visual)
                                last_visual_filter_time = sim_time
                            if visual_center is not None:
                                visual_kalman.update(
                                    visual_center,
                                    config["tracking"]["visual_kalman_measurement_noise_std_px"],
                                )
                                visual_kalman_updates += 1

                    if guidance_source == "camera" and visual_kalman.initialized:
                        visual_kalman.limit_velocity(
                            config["tracking"]["visual_kalman_max_velocity_px_s"]
                        )
                        predicted = visual_kalman.snapshot()
                        focal_px = float(sensor["focal_length_px"])
                        optical_correction = optical_yaw_correction(
                            predicted["x_m"], frame.shape[1], focal_px
                        )
                        optical_pitch_delta = optical_pitch_correction(
                            predicted["y_m"], frame.shape[0], focal_px
                        )
                        camera_yaw += optical_correction
                        camera_pitch += optical_pitch_delta
                        pixel_error = predicted["x_m"] - frame.shape[1] / 2.0
                        vertical_pixel_error = predicted["y_m"] - frame.shape[0] / 2.0
                        if bearing_only_camera and bearing_rate_available:
                            visual_los_rate = filtered_bearing_yaw_rate
                            vertical_los_rate = filtered_bearing_elevation_rate
                        elif not bearing_only_camera:
                            visual_los_rate = (
                                -predicted["vx_mps"] * focal_px
                                / (focal_px * focal_px + pixel_error * pixel_error)
                            )
                            vertical_los_rate = (
                                -predicted["vy_mps"] * focal_px
                                / (
                                    focal_px * focal_px
                                    + vertical_pixel_error * vertical_pixel_error
                                )
                            )
                        if selected is not None:
                            selected_width = selected["xyxy"][2] - selected["xyxy"][0]
                            lock_center_error = config["tracking"][
                                "terminal_course_lock_center_error_px"
                            ]
                            lock_los_rate = math.radians(config["tracking"][
                                "terminal_course_lock_los_rate_deg_s"
                            ])
                            if (
                                selected_width >= config["tracking"][
                                    "terminal_course_lock_bbox_width_px"
                                ]
                                and abs(pixel_error) <= lock_center_error
                                and abs(vertical_pixel_error) <= lock_center_error
                                and visual_los_rate is not None
                                and vertical_los_rate is not None
                                and abs(visual_los_rate) <= lock_los_rate
                                and abs(vertical_los_rate) <= lock_los_rate
                            ):
                                terminal_course_locked = True
                        if (not terminal_course_locked
                                and visual_los_rate is not None
                                and vertical_los_rate is not None):
                            commanded_rate = (
                                config["tracking"]["proportional_navigation_gain"]
                                * visual_los_rate
                            )
                            rate_limit = math.radians(
                                config["tracking"]["maximum_navigation_turn_rate_deg_s"]
                            )
                            navigation_turn_rate = max(
                                -rate_limit, min(rate_limit, commanded_rate)
                            )
                            commanded_climb_rate = (
                                config["tracking"]["proportional_navigation_gain"]
                                * vertical_los_rate
                            )
                            navigation_climb_rate = max(
                                -rate_limit, min(rate_limit, commanded_climb_rate)
                            )
                            if bearing_only_camera:
                                flight_heading += navigation_turn_rate * dt
                                flight_climb_angle += navigation_climb_rate * dt
                                flight_climb_angle = max(
                                    -math.radians(30.0),
                                    min(math.radians(30.0), flight_climb_angle),
                                )
                        visual_filter_state = {
                            "initialized": True,
                            "x_px": predicted["x_m"], "y_px": predicted["y_m"],
                            "vx_px_s": predicted["vx_mps"],
                            "vy_px_s": predicted["vy_mps"],
                            "measurement_used": visual_center is not None,
                        }
                        # Account for the commanded camera rotation in the
                        # filter coordinate frame. Velocity is retained so the
                        # filter continues leading between YOLO frames.
                        visual_kalman.translate_position([
                            frame.shape[1] / 2.0 - predicted["x_m"],
                            frame.shape[0] / 2.0 - predicted["y_m"],
                        ])
                    if selected is not None and events["first_visual_detection"] is None:
                        events["first_visual_detection"] = {
                            "time_s": sim_time, "separation_m": separation,
                            "center_range_m": center_range, "confidence": selected["confidence"],
                            "frame": frames,
                        }
                    if track["track_confirmed"] and events["confirmed_visual_track"] is None:
                        events["confirmed_visual_track"] = {
                            "time_s": sim_time, "separation_m": separation,
                            "center_range_m": center_range, "frame": frames,
                        }
                    frame_performance_ms["tracking_guidance"] = (
                        time.perf_counter() - tracking_stage_started
                    ) * 1000.0
                    phase = debug_phase(
                        launched, guidance_source,
                        events["first_visual_detection"] is not None,
                        events["confirmed_visual_track"] is not None,
                    )
                    phase_frame_counts[phase] += 1
                    trajectory_history.append({
                        "target_xy": target[:2].tolist(),
                        "pursuer_xy": pursuer[:2].tolist(),
                        "phase": phase,
                    })
                    camera_lines = [
                        f"RADAR-CUED INTERCEPT  t={sim_time:.1f}s  phase={phase.upper()}",
                        f"target center range={center_range:.1f}m  separation={separation:.1f}m",
                        f"Shahed={target_speed_instant*3.6:.0f}km/h  "
                        f"pursuer={pursuer_speed*3.6:.0f}km/h  dz={target[2]-pursuer[2]:+.1f}m",
                        f"radar={'OFF' if guidance_source == 'camera' else 'TRACK' if inside else 'STANDBY'}  "
                        f"RadarKF={'FROZEN' if guidance_source == 'camera' else 'ON' if estimate['initialized'] else 'OFF'}  "
                        f"VisualKF={'UPDATE' if visual_filter_state['measurement_used'] else 'PREDICT' if visual_filter_state['initialized'] else 'OFF'}  "
                        f"candidate={'YES' if candidate else 'NO'}  YOLO={'DETECTED' if selected else 'SEARCH'}",
                        f"guidance={guidance_source.upper()}  navigation="
                        f"{'CAMERA_BEARING_ONLY_PN' if guidance_source == 'camera' and bearing_only_camera else 'YOLO_3D_PREDICTED_INTERCEPT' if guidance_source == 'camera' else 'RADAR_3D_PREDICTED_INTERCEPT'}  "
                        f"terminal_lock={'ON' if terminal_course_locked else 'OFF'}",
                        f"launch={'ACTIVE' if launched else 'HOLD'} "
                        f"trigger={scenario['launch_trigger']}  target_bank={target_bank_deg:+.1f}deg "
                        f"turn_radius={'straight' if target_turn_radius_m is None else f'{target_turn_radius_m:.0f}m'}",
                        f"miss_guard={'ARMED' if miss_monitor.armed else 'STANDBY'}  "
                        f"min={minimum_separation:.1f}m  opening="
                        f"{miss_monitor.opening_frames}/{miss_monitor.consecutive_frames}",
                        f"physical_contact={'YES' if physical_contact_this_frame else 'NO'}  "
                        f"Gazebo={'YES' if gazebo_contact_this_frame else 'NO'}  "
                        f"CCD={'YES' if swept_contact_this_frame else 'NO'}  "
                        f"proximity_{scenario['collision_distance_m']:.1f}m="
                        f"{'YES' if proximity_this_frame else 'NO'}",
                    ]
                    annotation_started = time.perf_counter()
                    annotated = add_phase_overlay(
                        annotate_camera(frame, camera_lines, boxes, selected), phase
                    )
                    frame_performance_ms["camera_annotation"] = (
                        time.perf_counter() - annotation_started
                    ) * 1000.0
                    if (events["camera_handoff"] is not None
                            and events["camera_handoff"]["frame"] == frames):
                        cv2.imwrite(str(output_dir / "camera_handoff.png"), annotated)
                    if (selected is not None and events["first_visual_detection"]["frame"] == frames):
                        cv2.imwrite(str(output_dir / "first_visual_detection.png"), annotated)
                    if (track["track_confirmed"] and events["confirmed_visual_track"]["frame"] == frames):
                        cv2.imwrite(str(output_dir / "confirmed_visual_track.png"), annotated)
                    if collision_this_frame:
                        cv2.imwrite(str(output_dir / "collision.png"), annotated)
                    if physical_contact_this_frame:
                        cv2.imwrite(str(output_dir / "physical_contact.png"), annotated)
                    if miss_abort_this_frame:
                        cv2.imwrite(str(output_dir / "miss_abort.png"), annotated)
                    camera_write_started = time.perf_counter()
                    video.write(annotated)
                    if phase not in phase_camera_videos:
                        phase_camera_videos[phase] = Video(
                            videos_dir / "camera" / f"{phase}.mp4",
                            output_config["video_fps"],
                            (camera_config["width"], camera_config["height"]),
                        )
                    phase_camera_videos[phase].write(annotated)
                    frame_performance_ms["camera_video_write"] = (
                        time.perf_counter() - camera_write_started
                    ) * 1000.0
                    topdown_render_started = time.perf_counter()
                    final_radar = render_radar(
                        output_config["radar_width"], output_config["radar_height"],
                        scenario["radar_radius_m"], target[:2].tolist(),
                        pursuer[:2].tolist(), estimate,
                        sim_time, separation, inside and guidance_source != "camera",
                        track["track_confirmed"],
                        guidance_source, (
                            visual_intercept_point
                            if guidance_source == "camera" else radar_intercept_point
                        ),
                        phase, trajectory_history,
                    )
                    frame_performance_ms["topdown_render"] = (
                        time.perf_counter() - topdown_render_started
                    ) * 1000.0
                    topdown_write_started = time.perf_counter()
                    radar_video.write(final_radar)
                    if phase not in phase_topdown_videos:
                        phase_topdown_videos[phase] = Video(
                            videos_dir / "topdown" / f"{phase}.mp4",
                            output_config["video_fps"],
                            (output_config["radar_width"], output_config["radar_height"]),
                        )
                    phase_topdown_videos[phase].write(final_radar)
                    frame_performance_ms["topdown_video_write"] = (
                        time.perf_counter() - topdown_write_started
                    ) * 1000.0
                    frame_performance_ms["frame_total"] = (
                        time.perf_counter() - frame_wall_started
                    ) * 1000.0
                    for stage_name, stage_value in frame_performance_ms.items():
                        if stage_value is not None:
                            performance_samples[stage_name].append(stage_value)
                    record = {
                        "frame": frames, "sim_time_s": sim_time,
                        "target_position_m": target.tolist(), "target_center_range_m": center_range,
                        "target_velocity_mps": target_velocity.tolist(),
                        "target_speed_kmh": target_speed_instant * 3.6,
                        "target_heading_deg": math.degrees(target_heading),
                        "target_bank_deg": target_bank_deg,
                        "target_turn_radius_m": target_turn_radius_m,
                        "pursuer_position_m": pursuer.tolist(), "pursuer_speed_kmh": pursuer_speed * 3.6,
                        "separation_m": separation,
                        "launched": launched,
                        "radar_active": inside and guidance_source != "camera",
                        "guidance_source": guidance_source,
                        "debug_phase": phase,
                        "navigation_source": (
                            "camera_bearing_only_proportional_navigation"
                            if guidance_source == "camera" and bearing_only_camera
                            else "yolo_visual_3d_kalman_predicted_intercept"
                            if guidance_source == "camera"
                            else "radar_3d_predicted_intercept" if entered else "standby"
                        ),
                        "radar_measurement_m": None if radar_measurement is None else radar_measurement.tolist(),
                        "kalman": estimate,
                        "candidate": None if candidate is None else candidate.to_dict(),
                        "yolo_inference_attempted": inference_attempted,
                        "yolo_inference_roi_mode": inference_roi_mode,
                        "yolo_inference_size": active_inference_size,
                        "yolo_roi_size_px": active_roi_size,
                        "yolo_detection": selected,
                        "visual_kalman": visual_filter_state,
                        "optical_yaw_correction_deg": (
                            None if optical_correction is None
                            else math.degrees(optical_correction)
                        ),
                        "visual_los_rate_deg_s": (
                            None if visual_los_rate is None
                            else math.degrees(visual_los_rate)
                        ),
                        "vertical_los_rate_deg_s": (
                            None if vertical_los_rate is None
                            else math.degrees(vertical_los_rate)
                        ),
                        "navigation_turn_rate_deg_s": math.degrees(navigation_turn_rate),
                        "navigation_climb_rate_deg_s": math.degrees(navigation_climb_rate),
                        "flight_heading_deg": math.degrees(flight_heading),
                        "flight_climb_angle_deg": math.degrees(flight_climb_angle),
                        "camera_yaw_deg": math.degrees(camera_yaw),
                        "camera_pitch_deg": math.degrees(camera_pitch),
                        "radar_intercept_point_m": radar_intercept_point,
                        "radar_intercept_eta_s": radar_intercept_time_s,
                        "visual_world_measurement_m": (
                            None if visual_world_measurement is None
                            else visual_world_measurement.tolist()
                        ),
                        "visual_bbox_range_m": visual_bbox_range_m,
                        "visual_world_kalman": visual_world_kalman.snapshot(),
                        "visual_intercept_point_m": visual_intercept_point,
                        "visual_intercept_eta_s": visual_intercept_time_s,
                        "terminal_course_locked": terminal_course_locked,
                        "proximity_threshold_reached": proximity_this_frame,
                        "physical_contact": physical_contact_this_frame,
                        "gazebo_contact": gazebo_contact_this_frame,
                        "continuous_collider_contact": swept_contact_this_frame,
                        "swept_contact": swept_contact,
                        "miss_abort_monitor": miss_monitor.snapshot(),
                        "visual_track": track, "inference_ms": inference_ms,
                        "optical_flow": {
                            "active": optical_flow_tracker.initialized,
                            "measurement": optical_flow_measurement,
                            "updates": optical_flow_updates,
                            "failures": optical_flow_failures,
                        },
                        "bearing_only": {
                            "enabled": bearing_only_camera,
                            "yaw_rad": bearing_yaw,
                            "elevation_rad": bearing_elevation,
                            "yaw_rate_rad_s": (
                                filtered_bearing_yaw_rate
                                if bearing_rate_available else None
                            ),
                            "elevation_rate_rad_s": (
                                filtered_bearing_elevation_rate
                                if bearing_rate_available else None
                            ),
                        },
                        "performance_ms": frame_performance_ms,
                    }
                    records.write(json.dumps(record, separators=(",", ":")) + "\n")
                    previous_target_position = target.tolist()
                    previous_pursuer_position = pursuer.tolist()
                    frames += 1
                    if collision_this_frame:
                        reason = (
                            "physical_contact"
                            if physical_contact_this_frame else "collision"
                        )
                        print(
                            f"[INTERCEPT] {reason} t={sim_time:.2f}s "
                            f"separation={separation:.2f}m "
                            f"sources={events['collision'].get('sources', [])}",
                            flush=True,
                        )
                        break
                    if miss_abort_this_frame:
                        reason = "missed_after_closest_approach"
                        print(
                            f"[INTERCEPT] miss abort t={sim_time:.2f}s "
                            f"separation={separation:.2f}m "
                            f"minimum={minimum_separation:.2f}m "
                            f"opening_frames={miss_monitor.opening_frames}",
                            flush=True,
                        )
                        break
                else:
                    reason = "maximum_sim_time"
                service("control", "WorldControl", "pause: true")
            finally:
                if loop_wall_started is not None:
                    loop_wall_finished = time.monotonic()
                if client is not None:
                    client.close()
                    client = None
                stop_processes(processes)
    finally:
        if video is not None:
            video.close()
        if radar_video is not None:
            radar_video.close()
        for phase_video in phase_camera_videos.values():
            phase_video.close()
        for phase_video in phase_topdown_videos.values():
            phase_video.close()
        del transport_node
        if previous_partition is None:
            os.environ.pop("GZ_PARTITION", None)
        else:
            os.environ["GZ_PARTITION"] = previous_partition

    if final_radar is not None:
        cv2.imwrite(str(output_dir / "radar_final.png"), final_radar)
    loop_wall_seconds = (
        None if loop_wall_started is None or loop_wall_finished is None
        else loop_wall_finished - loop_wall_started
    )
    performance = {
        "simulated_time_s": last_sim_time,
        "loop_wall_time_s": loop_wall_seconds,
        "processed_fps_wall": (
            None if not loop_wall_seconds else frames / loop_wall_seconds
        ),
        "real_time_factor": (
            None if not loop_wall_seconds else last_sim_time / loop_wall_seconds
        ),
        "stage_timings_ms": {
            name: timing_summary(values)
            for name, values in performance_samples.items()
        },
    }
    phase_manifest = {
        "colors_bgr": {phase: list(PHASE_COLORS[phase]) for phase in DEBUG_PHASES},
        "frames": phase_frame_counts,
        "camera": {
            phase: f"videos/camera/{phase}.mp4"
            for phase in phase_camera_videos
        },
        "topdown": {
            phase: f"videos/topdown/{phase}.mp4"
            for phase in phase_topdown_videos
        },
        "combined": {
            "camera": "intercept_rgb.mp4",
            "topdown": "radar_topdown.mp4",
        },
    }
    (output_dir / "phase_manifest.json").write_text(
        json.dumps(phase_manifest, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "status": "complete",
        "evaluation_only": evaluation_only,
        "termination_reason": reason,
        "scenario": scenario,
        "target_maneuver": maneuver,
        "target_flight_path": flight_path,
        "physical_contact_config": physical_contact_config,
        "deployment_target": config["deployment_target"],
        "physical_collision_geometry": {
            "target_box_size_m": world["target_collision_box_size_m"],
            "pursuer_radius_m": world["pursuer_collision_radius_m"],
            "contact_topic": world["physical_contact_topic"],
        },
        "camera": camera_config,
        "detector": {
            **{key: value for key, value in detector.items() if key != "weights"},
            "model_artifact": str(detector["weights"]),
            "backend": (
                "tensorrt" if Path(str(detector["weights"])).suffix == ".engine"
                else "pytorch"
            ),
        },
        "camera_handoff_mode": handoff_mode,
        "events": events,
        "frames_processed": frames,
        "frames_with_yolo_detection": detections,
        "camera_handoff_count": camera_handoff_count,
        "bearing_only_camera_guidance": bearing_only_camera,
        "optical_flow_updates": optical_flow_updates,
        "optical_flow_failures": optical_flow_failures,
        "visual_kalman_measurement_updates": visual_kalman_updates,
        "visual_world_kalman_measurement_updates": visual_world_kalman_updates,
        "radar_intercept_updates": radar_intercept_updates,
        "radar_intercept_point_m": radar_intercept_point,
        "visual_intercept_point_m": visual_intercept_point,
        "terminal_course_locked": terminal_course_locked,
        "minimum_separation_m": minimum_separation,
        "collision_reached": events["collision"] is not None,
        "physical_contact_reached": events["physical_contact"] is not None,
        "gazebo_contact_reached": bool(
            events["physical_contact"]
            and "gazebo_contact_sensor" in events["physical_contact"]["sources"]
        ),
        "continuous_collider_contact_reached": bool(
            events["physical_contact"]
            and "continuous_collider_sweep" in events["physical_contact"]["sources"]
        ),
        "proximity_threshold_reached": events["proximity_threshold"] is not None,
        "miss_abort_triggered": events["miss_abort"] is not None,
        "miss_abort_final": miss_monitor.snapshot(),
        "performance": performance,
        "phase_recordings": phase_manifest,
        "kalman_final": kalman.snapshot(),
        "visual_kalman_final": visual_kalman.snapshot(),
        "visual_world_kalman_final": visual_world_kalman.snapshot(),
        "outputs": {"video": "intercept_rgb.mp4", "radar_video": "radar_topdown.mp4",
                    "phase_manifest": "phase_manifest.json",
                    "performance_report": "performance_report.md",
                    "frames": "frames.jsonl", "radar_final": "radar_final.png",
                    "physical_contact": (
                        "physical_contact.png"
                        if events["physical_contact"] is not None else None
                    ),
                    "miss_abort": (
                        "miss_abort.png" if events["miss_abort"] is not None else None
                    )},
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    performance_lines = [
        "# Interception performance and debug report", "",
        f"- Termination: `{reason}`",
        f"- Frames: {frames}",
        f"- Simulated time: {last_sim_time:.3f} s",
        f"- Loop wall time: {loop_wall_seconds:.3f} s" if loop_wall_seconds else "- Loop wall time: unavailable",
        f"- Processed FPS (including Gazebo and debug video encoding): "
        f"{performance['processed_fps_wall']:.2f}" if performance["processed_fps_wall"] else "- Processed FPS: unavailable",
        f"- Real-time factor: {performance['real_time_factor']:.3f}" if performance["real_time_factor"] else "- Real-time factor: unavailable",
        "", "## Per-stage wall latency", "",
        "| Stage | Samples | Mean ms | P50 ms | P95 ms | Max ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, summary in performance["stage_timings_ms"].items():
        if summary["count"]:
            performance_lines.append(
                f"| {name} | {summary['count']} | {summary['mean']:.3f} | "
                f"{summary['p50']:.3f} | {summary['p95']:.3f} | "
                f"{summary['maximum']:.3f} |"
            )
    performance_lines.extend([
        "", "## Phase recordings", "",
        "| Phase | Frames | Camera | Top-down |", "|---|---:|---|---|",
    ])
    for phase in DEBUG_PHASES:
        if phase_frame_counts[phase]:
            performance_lines.append(
                f"| {phase} | {phase_frame_counts[phase]} | "
                f"`videos/camera/{phase}.mp4` | `videos/topdown/{phase}.mp4` |"
            )
    performance_lines.extend([
        "", "The combined camera and top-down videos retain every frame. Their",
        "phase borders and top-down pursuer trajectory use the colors listed in",
        "`phase_manifest.json`. Video encoding is included in `frame_total`; it is",
        "debug overhead and is not part of the minimal onboard flight pipeline.", "",
    ])
    (output_dir / "performance_report.md").write_text(
        "\n".join(performance_lines), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/intercept.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-speed-kmh", type=float)
    parser.add_argument("--pursuer-speed-kmh", type=float)
    parser.add_argument("--radar-radius-m", type=float)
    parser.add_argument("--closest-approach-m", type=float)
    parser.add_argument("--collision-distance-m", type=float)
    parser.add_argument("--miss-abort-arm-distance-m", type=float)
    parser.add_argument("--miss-abort-growth-m", type=float)
    parser.add_argument("--miss-abort-consecutive-frames", type=int)
    parser.add_argument("--camera-fov-deg", type=float)
    parser.add_argument("--scenario-random-seed", type=int)
    parser.add_argument("--maneuver-random-seed", type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--yolo-model", type=Path,
        help="Override the detector artifact (.pt or TensorRT .engine)",
    )
    parser.add_argument(
        "--yolo-imgsz", type=int,
        help="Use one static square YOLO/ROI size for acquisition and tracking",
    )
    parser.add_argument(
        "--handoff-mode",
        choices=("candidate", "first_yolo", "stable_yolo"),
        help="Camera takeover trigger used for a controlled comparison",
    )
    parser.add_argument("--candidate-handoff-min-area-px", type=int)
    parser.add_argument("--candidate-handoff-stable-frames", type=int)
    parser.add_argument("--acquisition-interval-frames", type=int)
    parser.add_argument("--candidate-confirmation-hits", type=int)
    parser.add_argument("--candidate-confirmation-window", type=int)
    parser.add_argument(
        "--candidate-handoff-requires-confirmation",
        action="store_true",
        help="Require temporal candidate confirmation before camera takeover",
    )
    parser.add_argument(
        "--evaluation-only", action="store_true",
        help="Keep the observer fixed and evaluate sensing/tracking only",
    )
    parser.add_argument("--timeout-sec", type=float, default=1800.0)
    parser.add_argument("--smoke", action="store_true",
                        help="Run one complete native-camera collision-validation trajectory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_intercept_config(args.config.resolve())
    scenario = config["intercept"]
    overrides = {
        "target_speed_kmh": args.target_speed_kmh,
        "pursuer_max_speed_kmh": args.pursuer_speed_kmh,
        "radar_radius_m": args.radar_radius_m,
        "closest_approach_m": args.closest_approach_m,
        "collision_distance_m": args.collision_distance_m,
        "miss_abort_arm_distance_m": args.miss_abort_arm_distance_m,
        "miss_abort_growth_m": args.miss_abort_growth_m,
    }
    for key, value in overrides.items():
        if value is not None:
            scenario[key] = positive(value, key)
    if args.miss_abort_consecutive_frames is not None:
        if args.miss_abort_consecutive_frames < 1:
            raise ValueError("miss_abort_consecutive_frames must be positive")
        scenario["miss_abort_consecutive_frames"] = args.miss_abort_consecutive_frames
    if args.camera_fov_deg is not None:
        config["camera"]["horizontal_fov_deg"] = positive(args.camera_fov_deg,
                                                             "camera_fov_deg")
    if args.scenario_random_seed is not None:
        scenario["random_seed"] = args.scenario_random_seed
    if args.maneuver_random_seed is not None:
        config["target_maneuver"]["random_seed"] = args.maneuver_random_seed
    if args.device is not None:
        config["detector"]["device"] = args.device
    if args.yolo_model is not None:
        model_path = args.yolo_model.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model artifact does not exist: {model_path}")
        config["detector"]["weights"] = str(model_path)
    if args.yolo_imgsz is not None:
        if args.yolo_imgsz < 320 or args.yolo_imgsz % 32:
            raise ValueError("yolo_imgsz must be >=320 and divisible by 32")
        for key in (
            "inference_size", "roi_size_px", "acquisition_inference_size",
            "acquisition_roi_size_px", "tracking_inference_size",
            "tracking_roi_size_px",
        ):
            config["detector"][key] = args.yolo_imgsz
    if args.handoff_mode is not None:
        config["classification"]["handoff_mode"] = args.handoff_mode
    if args.candidate_handoff_min_area_px is not None:
        if args.candidate_handoff_min_area_px < 1:
            raise ValueError("candidate_handoff_min_area_px must be positive")
        config["classification"][
            "candidate_handoff_min_area_px"
        ] = args.candidate_handoff_min_area_px
    if args.candidate_handoff_stable_frames is not None:
        if args.candidate_handoff_stable_frames < 1:
            raise ValueError("candidate_handoff_stable_frames must be positive")
        config["classification"][
            "candidate_handoff_stable_frames"
        ] = args.candidate_handoff_stable_frames
    if args.candidate_handoff_requires_confirmation:
        config["classification"][
            "candidate_handoff_requires_confirmation"
        ] = True
    acquisition_overrides = {
        "processing_interval_frames": args.acquisition_interval_frames,
        "confirmation_hits": args.candidate_confirmation_hits,
        "confirmation_window": args.candidate_confirmation_window,
    }
    for key, value in acquisition_overrides.items():
        if value is not None:
            if value < 1:
                raise ValueError(f"acquisition.{key} must be positive")
            config["acquisition"][key] = value
    if config["acquisition"]["confirmation_hits"] > config["acquisition"][
        "confirmation_window"
    ]:
        raise ValueError(
            "acquisition.confirmation_hits must not exceed confirmation_window"
        )
    if args.evaluation_only:
        scenario["evaluation_only"] = True
    if args.smoke:
        # There is only one case. Keep full sensor/control cadence so a smoke
        # result is temporally representative; collision still ends it early.
        scenario["maximum_sim_time_s"] = min(scenario["maximum_sim_time_s"], 180.0)
    if args.dry_run:
        print(yaml.safe_dump(config, sort_keys=False))
        return
    from ultralytics import YOLO
    model = YOLO(config["detector"]["weights"])
    class_ids = [index for index, name in model.names.items()
                 if name.casefold() == str(config["detector"]["class_name"]).casefold()]
    if len(class_ids) != 1:
        raise ValueError(f"expected one target class, got {model.names}")
    output = args.output
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "recordings" / f"intercept_{stamp}_{os.getpid()}"
    def stop_requested(_signum, _frame):
        raise KeyboardInterrupt("termination requested")

    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    result = run(config, output.resolve(), model, class_ids[0], positive(args.timeout_sec, "timeout"))
    print(json.dumps({"output": str(output.resolve()), **result}, indent=2))


if __name__ == "__main__":
    main()
