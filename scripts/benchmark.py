"""Measure first and first-three-frame Shahed detections during a camera approach."""

from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
from datetime import datetime, timezone
import json
from itertools import product
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import yaml

from gazebo_service_client import GazeboServiceClient
from acquisition_pipeline import (
    ClassificationTracker,
    EarlyAcquisition,
    apply_motion_blur,
    crop_box_roi,
    crop_candidate_roi,
    translate_box,
)
from world_builder import WORLD_NAME, build_world


ROOT = Path(__file__).resolve().parents[1]
GAZEBO_MINIMUM_HFOV_DEG = math.degrees(0.1)
STAGE_VIDEO_TITLES = {
    "first_candidate": "FIRST CANDIDATE",
    "confirmed_acquisition": "CONFIRMED ACQUISITION",
    "first_classification": "FIRST CLASSIFICATION",
    "stable_classification": "STABLE CLASSIFICATION",
    "confirmed_track": "CONFIRMED TRACK",
    "stable_track": "STABLE TRACK",
}


def finite_positive(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping")
    for section in (
        "benchmark", "rendering", "motion", "acquisition", "classification", "tracking",
        "cameras", "detector", "target", "output",
    ):
        if not isinstance(data.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    rendering = data["rendering"]
    if rendering.get("engine") != "ogre2":
        raise ValueError("rendering.engine must be ogre2 for GPU camera rendering")
    rendering["headless"] = bool(rendering.get("headless", True))
    if not rendering["headless"]:
        raise ValueError("rendering.headless must remain true for native batch runs")
    benchmark = data["benchmark"]
    speeds = [finite_positive(value, "speed") for value in benchmark["speeds_kmh"]]
    if len(speeds) != len(set(speeds)):
        raise ValueError("speeds_kmh must contain distinct values")
    benchmark["speeds_kmh"] = speeds
    for key in ("start_distance_m", "minimum_distance_m", "altitude_m", "sample_rate_hz"):
        benchmark[key] = finite_positive(benchmark[key], key)
    benchmark["required_consecutive_detections"] = int(
        benchmark["required_consecutive_detections"]
    )
    benchmark["maximum_frames_per_case"] = int(benchmark["maximum_frames_per_case"])
    if benchmark["required_consecutive_detections"] < 2:
        raise ValueError("required_consecutive_detections must be at least 2")
    if benchmark["maximum_frames_per_case"] < 1:
        raise ValueError("maximum_frames_per_case must be positive")
    if benchmark["minimum_distance_m"] >= benchmark["start_distance_m"]:
        raise ValueError("minimum_distance_m must be below start_distance_m")
    if benchmark.get("confirmation_policy") not in {"all_sensors", "any_sensor"}:
        raise ValueError("confirmation_policy must be all_sensors or any_sensor")
    if benchmark.get("stop_policy") not in {
        "any_sensor_stable_track", "all_sensors_stable_track", "minimum_distance_only"
    }:
        raise ValueError(
            "stop_policy must be any_sensor_stable_track, "
            "all_sensors_stable_track or minimum_distance_only"
        )
    benchmark["frame_queue_size"] = int(benchmark["frame_queue_size"])
    if benchmark["frame_queue_size"] < 1:
        raise ValueError("frame_queue_size must be positive")

    motion = data["motion"]
    for key in ("direction_world", "direction_camera"):
        values = [float(value) for value in motion[key]]
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"motion.{key} must contain three finite values")
        if math.sqrt(sum(value * value for value in values)) <= 0.0:
            raise ValueError(f"motion.{key} must be non-zero")
        motion[key] = values
    motion["exposure_s"] = finite_positive(motion["exposure_s"], "motion.exposure_s")
    motion["blur_samples"] = int(motion["blur_samples"])
    if motion["blur_samples"] < 1 or motion["blur_samples"] > 31:
        raise ValueError("motion.blur_samples must be in [1, 31]")

    acquisition = data["acquisition"]
    integer_keys = (
        "difference_threshold", "min_blob_area_px", "max_blob_area_px",
        "max_blob_dimension_px", "confirmation_hits", "confirmation_window",
        "max_missed_frames", "roi_size_px",
    )
    for key in integer_keys:
        acquisition[key] = int(acquisition[key])
    acquisition["association_radius_px"] = finite_positive(
        acquisition["association_radius_px"], "acquisition.association_radius_px"
    )
    acquisition["background_alpha"] = finite_positive(
        acquisition["background_alpha"], "acquisition.background_alpha"
    )
    acquisition["roi_enabled"] = bool(acquisition["roi_enabled"])
    if not 1 <= acquisition["difference_threshold"] <= 255:
        raise ValueError("difference_threshold must be in [1, 255]")
    if not 1 <= acquisition["min_blob_area_px"] <= acquisition["max_blob_area_px"]:
        raise ValueError("invalid acquisition blob area range")
    if acquisition["confirmation_hits"] > acquisition["confirmation_window"]:
        raise ValueError("acquisition confirmation hits exceed its window")
    if not 0.0 < acquisition["background_alpha"] <= 1.0:
        raise ValueError("background_alpha must be in (0, 1]")

    classification = data["classification"]
    classification["stable_hits"] = int(classification["stable_hits"])
    classification["stability_window"] = int(classification["stability_window"])
    if not 1 <= classification["stable_hits"] <= classification["stability_window"]:
        raise ValueError("invalid classification stability window")

    tracking = data["tracking"]
    for key in (
        "confirmation_hits", "confirmation_window", "stable_frames",
        "max_missed_frames",
    ):
        tracking[key] = int(tracking[key])
    tracking["association_radius_px"] = finite_positive(
        tracking["association_radius_px"], "tracking.association_radius_px"
    )
    tracking["position_alpha"] = finite_positive(
        tracking["position_alpha"], "tracking.position_alpha"
    )
    if tracking["confirmation_hits"] > tracking["confirmation_window"]:
        raise ValueError("tracking confirmation hits exceed its window")
    if not 0.0 < tracking["position_alpha"] <= 1.0:
        raise ValueError("tracking.position_alpha must be in (0, 1]")

    cameras = data["cameras"]
    if set(cameras) != {"tele_rgb"}:
        raise ValueError("cameras must contain only tele_rgb")
    for name, camera in cameras.items():
        if not isinstance(camera, dict):
            raise ValueError(f"Camera {name} must be a mapping")
        camera["width"] = int(camera["width"])
        camera["height"] = int(camera["height"])
        camera["fps"] = finite_positive(camera["fps"], f"{name}.fps")
        camera["horizontal_fov_deg"] = finite_positive(
            camera["horizontal_fov_deg"], f"{name}.horizontal_fov_deg"
        )
        camera["far_clip_m"] = finite_positive(
            camera["far_clip_m"], f"{name}.far_clip_m"
        )
        if camera["width"] < 320 or camera["height"] < 256:
            raise ValueError(f"Camera {name} resolution is too small")
        if not GAZEBO_MINIMUM_HFOV_DEG <= camera["horizontal_fov_deg"] < 120.0:
            raise ValueError(
                f"{name}.horizontal_fov_deg must be at least "
                f"{GAZEBO_MINIMUM_HFOV_DEG:.3f} and below 120"
            )
        if camera["far_clip_m"] <= benchmark["start_distance_m"]:
            raise ValueError(f"{name}.far_clip_m must exceed start_distance_m")
        if camera.get("mode") != "rgb":
            raise ValueError(f"{name}.mode must be rgb")
        if not str(camera.get("profile", "")).strip():
            raise ValueError(f"{name}.profile is required")
    detector = data["detector"]
    detector["confidence_threshold"] = finite_positive(
        detector["confidence_threshold"], "confidence_threshold"
    )
    detector["iou_threshold"] = finite_positive(detector["iou_threshold"], "iou_threshold")
    detector["inference_size"] = int(detector["inference_size"])
    detector["center_gate_fraction"] = finite_positive(
        detector["center_gate_fraction"], "center_gate_fraction"
    )
    if detector["confidence_threshold"] > 1.0 or detector["iou_threshold"] > 1.0:
        raise ValueError("Detection thresholds must be <= 1")
    if detector["center_gate_fraction"] > 0.5:
        raise ValueError("center_gate_fraction must be <= 0.5")
    for section, key in ((detector, "weights"), (data["target"], "model_sdf")):
        candidate = Path(str(section[key]))
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        section[key] = str(candidate.resolve())
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
    output = data["output"]
    output["save_video"] = bool(output.get("save_video", True))
    if not output["save_video"]:
        raise ValueError("save_video must stay true because all benchmark runs record video")
    output["video_fps"] = finite_positive(output["video_fps"], "video_fps")
    output["radar_width"] = int(output["radar_width"])
    output["radar_height"] = int(output["radar_height"])
    if output["radar_width"] < 640 or output["radar_height"] < 360:
        raise ValueError("Radar video must be at least 640x360")
    return data


def stop_processes(processes: list[subprocess.Popen]) -> None:
    for process in reversed(processes):
        if process.poll() is not None:
            continue
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2.0)


class Video:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        import cv2

        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open MP4 writer: {path}")

    def write(self, frame) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


def render_radar(
    width: int,
    height: int,
    start_distance_m: float,
    observer_x_m: float,
    target_x_m: float,
    speed_kmh: float,
    flight_time_s: float,
    sensor_status: dict[str, dict[str, Any]],
    required_consecutive: int,
):
    """Render a simulator-ground-truth top-down overview with both objects."""
    import cv2
    import numpy as np

    frame = np.full((height, width, 3), (17, 24, 31), dtype=np.uint8)
    left, right = 90, width - 70
    center_y = height // 2
    usable = max(1.0, float(start_distance_m))

    def x_pixel(position_m: float) -> int:
        fraction = min(1.0, max(0.0, position_m / usable))
        return round(left + fraction * (right - left))

    cv2.putText(
        frame, "TOP-DOWN POSITION VIEW (SIMULATOR GROUND TRUTH)", (35, 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.83, (235, 240, 245), 2, cv2.LINE_AA,
    )
    cv2.line(frame, (left, center_y), (right, center_y), (95, 115, 128), 3, cv2.LINE_AA)
    tick_count = 10
    for index in range(tick_count + 1):
        x = round(left + index / tick_count * (right - left))
        cv2.line(frame, (x, center_y - 12), (x, center_y + 12), (120, 140, 152), 1)
        distance_km = start_distance_m * index / tick_count / 1000.0
        cv2.putText(
            frame, f"{distance_km:g} km", (x - 24, center_y + 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 194), 1, cv2.LINE_AA,
        )

    observer_x = x_pixel(observer_x_m)
    target_x = x_pixel(target_x_m)
    cv2.arrowedLine(
        frame, (observer_x - 38, center_y - 55), (observer_x + 22, center_y - 55),
        (255, 190, 55), 4, cv2.LINE_AA, tipLength=0.25,
    )
    cv2.circle(frame, (observer_x, center_y), 13, (255, 190, 55), -1, cv2.LINE_AA)
    target_triangle = np.array(
        [[target_x, center_y - 18], [target_x - 17, center_y + 15],
         [target_x + 17, center_y + 15]], dtype=np.int32,
    )
    cv2.fillConvexPoly(frame, target_triangle, (65, 85, 255), cv2.LINE_AA)
    cv2.putText(
        frame, "OBSERVER", (max(12, observer_x - 48), center_y - 76),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 210, 95), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, "STATIONARY TARGET", (max(12, target_x - 170), center_y - 38),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (105, 125, 255), 2, cv2.LINE_AA,
    )
    distance_m = max(0.0, target_x_m - observer_x_m)
    status_lines = [
        f"time={flight_time_s:.3f} s   speed={speed_kmh:g} km/h",
        f"observer_x={observer_x_m:.2f} m   target_x={target_x_m:.2f} m",
        f"separation={distance_m:.2f} m",
    ]
    for sensor_name in sensor_status:
        state = sensor_status.get(sensor_name, {})
        label = "RGB TELE"
        status_lines.append(
            f"{label}: detection={'YES' if state.get('detected') else 'NO'}  "
            f"streak={int(state.get('consecutive_count', 0))}/{required_consecutive}"
        )
    y = height - 145
    for index, line in enumerate(status_lines):
        color = (225, 232, 236)
        if line.startswith("RGB TELE:"):
            color = (100, 235, 130)
        cv2.putText(
            frame, line, (35, y + index * 27), cv2.FONT_HERSHEY_SIMPLEX,
            0.58, color, 1, cv2.LINE_AA,
        )
    return frame


def annotate_event(image, title: str, event: dict[str, Any], speed_kmh: float):
    import cv2

    output = image.copy()
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], 155), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.76, output, 0.24, 0.0, output)
    bbox = event["bbox_xyxy"]
    lines = [
        title,
        f"distance={event['distance_m']:.2f} m  speed={speed_kmh:g} km/h  "
        f"confidence={event['confidence']:.3f}",
        f"flight_time={event['flight_time_s']:.3f} s  frame={event['frame_id']}",
        f"bbox=({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f})  "
        f"size={bbox[2]-bbox[0]:.1f}x{bbox[3]-bbox[1]:.1f} px",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            output, line, (20, 34 + index * 32), cv2.FONT_HERSHEY_SIMPLEX,
            0.82 if index == 0 else 0.65,
            (0, 255, 255) if index == 0 else (255, 255, 255),
            2 if index == 0 else 1, cv2.LINE_AA,
        )
    return output


def draw_boxes(frame, boxes: list[dict[str, Any]], selected: dict[str, Any] | None):
    """Draw compact labels so a small target remains visible."""
    import cv2

    annotated = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = (round(value) for value in box["xyxy"])
        color = (0, 255, 0) if box is selected else (0, 200, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"{box.get('class_name', 'shahed')} {box['confidence']:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        label_y = max(text_height + 4, y1 - 5)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_height - 4),
            (x1 + text_width + 4, label_y + baseline),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            annotated, label, (x1 + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, color, 1, cv2.LINE_AA,
        )
    return annotated


def event_metadata(observation: dict[str, Any], box: dict[str, Any]) -> dict[str, Any]:
    return {
        "sensor": observation["sensor"],
        "frame_id": observation["frame_id"],
        "flight_time_s": observation["flight_time_s"],
        "distance_m": observation["distance_m"],
        "observer_x_m": observation["observer_x_m"],
        "target_x_m": observation["target_x_m"],
        "render_timestamp_s": observation["render_timestamp_s"],
        "confidence": box["confidence"],
        "bbox_xyxy": box["xyxy"],
        "bbox_width_px": box["xyxy"][2] - box["xyxy"][0],
        "bbox_height_px": box["xyxy"][3] - box["xyxy"][1],
    }


def flight_sample(
    frame_id: int, speed_kmh: float, sample_rate_hz: float, start_distance_m: float
) -> dict[str, float]:
    """Return exact kinematic state; the target position never changes."""
    flight_time = frame_id / sample_rate_hz
    observer_x = speed_kmh / 3.6 * flight_time
    return {
        "flight_time_s": flight_time,
        "observer_x_m": observer_x,
        "target_x_m": start_distance_m,
        "distance_m": start_distance_m - observer_x,
    }


def update_streak(streak: list, candidate, required: int) -> bool:
    """Update a consecutive-hit sequence and report confirmation."""
    if candidate is None:
        streak.clear()
        return False
    streak.append(candidate)
    if len(streak) > required:
        del streak[:-required]
    return len(streak) >= required


def save_event_pair(
    directory: Path,
    stem: str,
    title: str,
    candidate: dict[str, Any],
    speed_kmh: float,
) -> dict[str, Any]:
    import cv2

    raw_path = directory / f"{stem}_raw.png"
    yolo_path = directory / f"{stem}_yolo.png"
    evidence = annotate_event(candidate["annotated"], title, candidate["event"], speed_kmh)
    if not cv2.imwrite(str(raw_path), candidate["raw"]):
        raise RuntimeError(f"Failed to write {raw_path}")
    if not cv2.imwrite(str(yolo_path), evidence):
        raise RuntimeError(f"Failed to write {yolo_path}")
    saved = dict(candidate["event"])
    saved.update(raw_image=raw_path.name, yolo_image=yolo_path.name)
    return saved


def run_case_legacy(
    directory: Path,
    speed_kmh: float,
    config: dict,
    model,
    class_id: int,
    timeout_s: float,
) -> dict[str, Any]:
    import cv2
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    benchmark = config["benchmark"]
    detector = config["detector"]
    output_config = config["output"]
    camera = build_world(directory / "world.sdf", config)
    (directory / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")
    sensor_names = tuple(camera["sensors"])
    bridge_config = []
    for sensor in camera["sensors"].values():
        bridge_config.extend(
            [
                {
                    "ros_topic_name": sensor["image_topic"],
                    "gz_topic_name": sensor["image_topic"],
                    "ros_type_name": "sensor_msgs/msg/Image",
                    "gz_type_name": "gz.msgs.Image",
                    "direction": "GZ_TO_ROS",
                    "qos_profile": "SENSOR_DATA",
                },
                {
                    "ros_topic_name": sensor["camera_info_topic"],
                    "gz_topic_name": sensor["camera_info_topic"],
                    "ros_type_name": "sensor_msgs/msg/CameraInfo",
                    "gz_type_name": "gz.msgs.CameraInfo",
                    "direction": "GZ_TO_ROS",
                    "qos_profile": "SENSOR_DATA",
                },
            ]
        )
    bridge_path = directory / "bridge.yaml"
    bridge_path.write_text(yaml.safe_dump(bridge_config), encoding="utf-8")
    token = uuid.uuid4().hex
    domain_id = 80 + int(token[:6], 16) % 100
    environment = dict(
        os.environ,
        GZ_PARTITION="shahed_detection_" + token,
        ROS_DOMAIN_ID=str(domain_id),
    )
    processes: list[subprocess.Popen] = []
    client = None
    videos: dict[str, Video] = {}
    frames: dict[str, list[Image]] = {name: [] for name in sensor_names}
    camera_infos: dict[str, list[CameraInfo]] = {name: [] for name in sensor_names}
    states: dict[str, dict[str, Any]] = {
        name: {
            "first_detection": None,
            "streak": [],
            "confirmed_sequence": None,
            "inference_seconds": [],
            "frames_with_detection": 0,
        }
        for name in sensor_names
    }
    last_stamps = {name: -1.0 for name in sensor_names}
    final_observation = None
    final_radar = None
    reason = "unknown"

    rclpy.init(domain_id=domain_id)
    node = Node("shahed_detection_capture")
    converter = CvBridge()
    subscriptions = []
    for name, sensor in camera["sensors"].items():
        subscriptions.append(
            node.create_subscription(
                Image, sensor["image_topic"], frames[name].append, qos_profile_sensor_data
            )
        )
        subscriptions.append(
            node.create_subscription(
                CameraInfo,
                sensor["camera_info_topic"],
                camera_infos[name].append,
                qos_profile_sensor_data,
            )
        )

    def service(endpoint: str, kind: str, request: str) -> None:
        if client is None:
            raise RuntimeError("Gazebo service helper is unavailable")
        client.call(endpoint, kind, request)

    def fresh_image(sensor_name: str, after: float):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.01)
            if any(process.poll() is not None for process in processes):
                raise RuntimeError("Gazebo or ROS bridge exited; see gazebo.log")
            eligible = [
                message for message in frames[sensor_name]
                if message.header.stamp.sec + message.header.stamp.nanosec * 1e-9 > after + 1e-7
            ]
            if eligible:
                message = eligible[-1]
                frames[sensor_name].clear()
                stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
                return stamp, converter.imgmsg_to_cv2(message, "bgr8")
            service("control", "WorldControl", "pause: true, multi_step: 40")
        raise RuntimeError(f"No fresh {sensor_name} camera frame; see gazebo.log")

    def drain_camera_queues() -> dict[str, float]:
        """Consume every frame already queued before changing the camera pose."""
        quiet_deadline = time.monotonic() + 0.05
        while time.monotonic() < quiet_deadline:
            count_before = sum(len(messages) for messages in frames.values())
            rclpy.spin_once(node, timeout_sec=0.005)
            if sum(len(messages) for messages in frames.values()) > count_before:
                quiet_deadline = time.monotonic() + 0.05
        for name, messages in frames.items():
            if messages:
                last_stamps[name] = max(
                    last_stamps[name],
                    max(
                        message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
                        for message in messages
                    ),
                )
                messages.clear()
        return dict(last_stamps)

    def confirmation_reached() -> bool:
        confirmations = [
            states[name]["confirmed_sequence"] is not None for name in sensor_names
        ]
        if benchmark["confirmation_policy"] == "all_sensors":
            return all(confirmations)
        return any(confirmations)

    try:
        with (directory / "gazebo.log").open("w", encoding="utf-8") as gazebo_log, (
            directory / "frames.jsonl"
        ).open("w", encoding="utf-8") as records:
            try:
                subprocess.run(
                    ["bash", str(ROOT / "scripts/build_gazebo_service_client.sh")], check=True
                )
                client = GazeboServiceClient(
                    ROOT / ".cache/bin/gazebo_service_client", environment, gazebo_log
                )
                gazebo_command = ["gz", "sim", "-s"]
                if config["rendering"]["headless"] and sys.platform != "darwin":
                    gazebo_command.append("--headless-rendering")
                gazebo_command.append(str(directory / "world.sdf"))
                commands = (
                    gazebo_command,
                    [
                        "ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p",
                        "config_file:=" + str(bridge_path),
                    ],
                )
                for command in commands:
                    processes.append(
                        subprocess.Popen(
                            command, env=environment, stdout=gazebo_log, stderr=gazebo_log,
                            start_new_session=True,
                        )
                    )
                deadline = time.monotonic() + timeout_s
                required_service = f"/world/{WORLD_NAME}/set_pose"
                while required_service not in client.services():
                    if time.monotonic() >= deadline or any(
                        process.poll() is not None for process in processes
                    ):
                        raise RuntimeError("Gazebo startup failed; see gazebo.log")
                    time.sleep(0.1)

                for _ in range(100):
                    service("control", "WorldControl", "pause: true, multi_step: 40")
                    rclpy.spin_once(node, timeout_sec=0.05)
                    if all(frames[name] and camera_infos[name] for name in sensor_names):
                        for name in sensor_names:
                            last_stamps[name] = max(
                                message.header.stamp.sec
                                + message.header.stamp.nanosec * 1e-9
                                for message in frames[name]
                            )
                            frames[name].clear()
                        break
                else:
                    raise RuntimeError("RGB camera did not produce startup frames")

                camera["verified_camera_matrices"] = {}
                for name in sensor_names:
                    sensor = camera["sensors"][name]
                    info = camera_infos[name][-1]
                    if (info.width, info.height) != (sensor["width"], sensor["height"]):
                        raise RuntimeError(
                            f"Unexpected {name} CameraInfo resolution: {info.width}x{info.height}"
                        )
                    if not math.isclose(
                        info.k[0], sensor["focal_length_px"], rel_tol=0.0, abs_tol=1.0
                    ):
                        raise RuntimeError(
                            f"{name} focal length mismatch: requested "
                            f"{sensor['focal_length_px']}, got {info.k[0]}"
                        )
                    camera["verified_camera_matrices"][name] = list(info.k)
                (directory / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")

                for name in sensor_names:
                    sensor = camera["sensors"][name]
                    videos[name] = Video(
                        directory / f"{name}_yolo.mp4",
                        float(output_config["video_fps"]),
                        (sensor["width"], sensor["height"]),
                    )
                videos["radar"] = Video(
                    directory / "radar_topdown.mp4",
                    float(output_config["video_fps"]),
                    (int(output_config["radar_width"]), int(output_config["radar_height"])),
                )
                maximum_frames = int(benchmark["maximum_frames_per_case"])
                for frame_id in range(maximum_frames):
                    sample = flight_sample(
                        frame_id, speed_kmh, float(benchmark["sample_rate_hz"]),
                        float(benchmark["start_distance_m"]),
                    )
                    flight_time = sample["flight_time_s"]
                    observer_x = sample["observer_x_m"]
                    distance = sample["distance_m"]
                    if distance <= float(benchmark["minimum_distance_m"]):
                        reason = "minimum_distance_without_confirmation"
                        break
                    pose = (
                        f'name: "observer_camera", position: {{x: {observer_x}, y: 0, '
                        f'z: {float(benchmark["altitude_m"])}}}, '
                        "orientation: {x: 0, y: 0, z: 0, w: 1}"
                    )
                    pose_baseline_stamps = drain_camera_queues()
                    service("set_pose", "Pose", pose)
                    # At 30 Hz, 80 ms spans more than two camera periods. Requiring
                    # that timestamp prevents pre-pose DDS backlog from being used.
                    service("control", "WorldControl", "pause: true, multi_step: 80")
                    observation = {
                        "frame_id": frame_id,
                        "flight_time_s": flight_time,
                        "observer_x_m": observer_x,
                        "target_x_m": float(benchmark["start_distance_m"]),
                        "target_stationary": True,
                        "distance_m": distance,
                        "speed_kmh": speed_kmh,
                        "sensors": {},
                    }
                    required = int(benchmark["required_consecutive_detections"])
                    for name in sensor_names:
                        sensor = camera["sensors"][name]
                        stamp, rendered_frame = fresh_image(
                            name, pose_baseline_stamps[name] + 0.05
                        )
                        last_stamps[name] = stamp
                        if rendered_frame.shape[:2] != (
                            sensor["height"], sensor["width"]
                        ):
                            raise RuntimeError(
                                f"Unexpected {name} image shape: {rendered_frame.shape}"
                            )
                        frame = rendered_frame
                        inference_started = time.perf_counter()
                        prediction = model.predict(
                            source=frame,
                            imgsz=int(detector["inference_size"]),
                            conf=float(detector["confidence_threshold"]),
                            iou=float(detector["iou_threshold"]),
                            classes=[class_id],
                            device=str(detector["device"]),
                            verbose=False,
                        )[0]
                        inference_seconds = time.perf_counter() - inference_started
                        states[name]["inference_seconds"].append(inference_seconds)
                        boxes = []
                        if prediction.boxes is not None:
                            boxes = [
                                {
                                    "xyxy": [float(value) for value in xyxy],
                                    "confidence": float(confidence),
                                }
                                for xyxy, confidence in zip(
                                    prediction.boxes.xyxy.tolist(),
                                    prediction.boxes.conf.tolist(),
                                )
                            ]
                        gate_x = sensor["width"] * float(
                            detector["center_gate_fraction"]
                        )
                        gate_y = sensor["height"] * float(
                            detector["center_gate_fraction"]
                        )
                        matches = [
                            box
                            for box in boxes
                            if abs(
                                (box["xyxy"][0] + box["xyxy"][2]) / 2.0
                                - sensor["width"] / 2.0
                            )
                            <= gate_x
                            and abs(
                                (box["xyxy"][1] + box["xyxy"][3]) / 2.0
                                - sensor["height"] / 2.0
                            )
                            <= gate_y
                        ]
                        selected = max(
                            matches, key=lambda box: box["confidence"], default=None
                        )
                        sensor_observation = {
                            "render_timestamp_s": stamp,
                            "detected": selected is not None,
                            "boxes": boxes,
                            "selected_box": selected,
                            "consecutive_count": 0,
                            "inference_seconds": inference_seconds,
                            "image_mode": sensor["mode"],
                            "horizontal_fov_deg": sensor["horizontal_fov_deg"],
                            "resolution": [sensor["width"], sensor["height"]],
                        }
                        event_observation = {
                            **observation,
                            "render_timestamp_s": stamp,
                            "sensor": name,
                        }
                        annotated = draw_boxes(frame, boxes, selected)
                        if selected is not None:
                            states[name]["frames_with_detection"] += 1
                            event = event_metadata(event_observation, selected)
                            candidate = {
                                "event": event,
                                "raw": frame.copy(),
                                "annotated": annotated.copy(),
                            }
                            if states[name]["first_detection"] is None:
                                states[name]["first_detection"] = save_event_pair(
                                    directory,
                                    f"{name}_first_detection",
                                    f"FIRST {name.upper()} SHAHED DETECTION",
                                    candidate,
                                    speed_kmh,
                                )
                                print(
                                    f"speed={speed_kmh:g} km/h sensor={name} "
                                    f"first_detection={distance:.2f} m "
                                    f"confidence={selected['confidence']:.3f}",
                                    flush=True,
                                )
                            newly_confirmed = update_streak(
                                states[name]["streak"], candidate, required
                            )
                        else:
                            newly_confirmed = update_streak(
                                states[name]["streak"], None, required
                            )
                        sensor_observation["consecutive_count"] = len(
                            states[name]["streak"]
                        )

                        if (
                            newly_confirmed
                            and states[name]["confirmed_sequence"] is None
                        ):
                            confirmed_sequence = []
                            for sequence_index, candidate in enumerate(
                                states[name]["streak"], start=1
                            ):
                                confirmed_sequence.append(
                                    save_event_pair(
                                        directory,
                                        f"{name}_first_three_consecutive_{sequence_index:02d}",
                                        f"{name.upper()} CONSECUTIVE SHAHED DETECTION "
                                        f"{sequence_index}/{required}",
                                        candidate,
                                        speed_kmh,
                                    )
                                )
                            states[name]["confirmed_sequence"] = confirmed_sequence
                            print(
                                f"speed={speed_kmh:g} km/h sensor={name} "
                                f"confirmed_at={distance:.2f} m frames="
                                f"{[item['frame_id'] for item in confirmed_sequence]}",
                                flush=True,
                            )

                        if bool(output_config["save_all_raw_frames"]):
                            raw_directory = directory / f"{name}_raw_frames"
                            raw_directory.mkdir(exist_ok=True)
                            cv2.imwrite(
                                str(raw_directory / f"frame_{frame_id:06d}.jpg"), frame
                            )
                        overlay_lines = [
                            f"{name.upper()}  speed={speed_kmh:g} km/h  "
                            f"distance={distance:.1f} m  frame={frame_id}",
                            f"shahed={'YES' if selected else 'NO'}  consecutive="
                            f"{len(states[name]['streak'])}/{required}",
                        ]
                        start_y = sensor["height"] - 28 * len(overlay_lines) - 15
                        for line_index, line in enumerate(overlay_lines):
                            cv2.putText(
                                annotated,
                                line,
                                (18, start_y + line_index * 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.68,
                                (255, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                        videos[name].write(annotated)
                        observation["sensors"][name] = sensor_observation

                    final_radar = render_radar(
                        int(output_config["radar_width"]),
                        int(output_config["radar_height"]),
                        float(benchmark["start_distance_m"]),
                        observer_x,
                        float(benchmark["start_distance_m"]),
                        speed_kmh,
                        flight_time,
                        observation["sensors"],
                        required,
                    )
                    videos["radar"].write(final_radar)
                    records.write(json.dumps(observation, separators=(",", ":")) + "\n")
                    records.flush()
                    final_observation = observation

                    if confirmation_reached():
                        reason = benchmark["confirmation_policy"] + "_confirmed"
                        break
                    if (frame_id + 1) % 100 == 0:
                        detected_text = ",".join(
                            f"{name}={observation['sensors'][name]['detected']}"
                            for name in sensor_names
                        )
                        print(
                            f"speed={speed_kmh:g} km/h frame={frame_id + 1} "
                            f"distance={distance:.1f} m detections={detected_text}", flush=True,
                        )
                else:
                    reason = "maximum_frames"
            finally:
                if client is not None:
                    client.close()
                    client = None
                stop_processes(processes)
    finally:
        for video in videos.values():
            video.close()
        del subscriptions
        node.destroy_node()
        rclpy.shutdown()

    if final_radar is not None:
        radar_path = directory / "radar_final.png"
        if not cv2.imwrite(str(radar_path), final_radar):
            raise RuntimeError(f"Failed to write {radar_path}")

    sensor_results = {}
    for name in sensor_names:
        confirmed_sequence = states[name]["confirmed_sequence"] or []
        inference_times = states[name]["inference_seconds"]
        sensor = camera["sensors"][name]
        sensor_results[name] = {
            "image_mode": sensor["mode"],
            "profile": sensor["profile"],
            "resolution": [sensor["width"], sensor["height"]],
            "fps": sensor["fps"],
            "horizontal_fov_deg": sensor["horizontal_fov_deg"],
            "confirmed": bool(confirmed_sequence),
            "first_detection": states[name]["first_detection"],
            "first_three_consecutive_detections": confirmed_sequence,
            "confirmation_distance_m": (
                None if not confirmed_sequence else confirmed_sequence[-1]["distance_m"]
            ),
            "frames_with_detection": states[name]["frames_with_detection"],
            "mean_inference_ms": (
                None
                if not inference_times
                else 1000.0 * sum(inference_times) / len(inference_times)
            ),
            "video": f"{name}_yolo.mp4",
        }
    result = {
        "speed_kmh": speed_kmh,
        "target_stationary": True,
        "target_x_m": float(benchmark["start_distance_m"]),
        "confirmation_policy": benchmark["confirmation_policy"],
        "termination_reason": reason,
        "confirmed": confirmation_reached(),
        "sensors": sensor_results,
        "radar_video": "radar_topdown.mp4",
        "radar_final_image": "radar_final.png",
        "frames_processed": 0 if final_observation is None else final_observation["frame_id"] + 1,
        "end_distance_m": (
            float(benchmark["start_distance_m"])
            if final_observation is None else final_observation["distance_m"]
        ),
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _message_stamp(message) -> float:
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def _metric_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p95": None, "maximum": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        low, high = math.floor(position), math.ceil(position)
        if low == high:
            return ordered[low]
        return ordered[low] * (high - position) + ordered[high] * (position - low)

    return {
        "mean": sum(ordered) / len(ordered),
        "median": percentile(0.5),
        "p95": percentile(0.95),
        "maximum": ordered[-1],
    }


def _draw_pipeline(frame, candidate, boxes, selected, track: dict[str, Any], lines: list[str]):
    import cv2

    annotated = draw_boxes(frame, boxes, selected)
    if candidate is not None:
        candidate_bbox = (
            candidate["bbox_xyxy"] if isinstance(candidate, dict)
            else candidate.bbox_xyxy
        )
        x1, y1, x2, y2 = (round(value) for value in candidate_bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 255), 2)
        cv2.putText(
            annotated, "UNKNOWN_CANDIDATE", (max(0, x1), max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 210, 255), 1, cv2.LINE_AA,
        )
    if track.get("track_bbox_xyxy") is not None:
        x1, y1, x2, y2 = (round(value) for value in track["track_bbox_xyxy"])
        color = (255, 80, 210) if track["track_stable"] else (255, 150, 70)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            "STABLE_TRACK" if track["track_stable"] else "TRACK",
            (max(0, x1), max(18, y1 - 22)), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, color, 1, cv2.LINE_AA,
        )
    start_y = max(24, frame.shape[0] - 30 * len(lines) - 12)
    for index, line in enumerate(lines):
        cv2.putText(
            annotated, line, (18, start_y + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return annotated


def _draw_stage_video(
    frame,
    stage: str,
    candidate,
    selected: dict[str, Any] | None,
    positive_selected: dict[str, Any] | None,
    track: dict[str, Any],
    milestone: dict[str, Any] | None,
    sensor_name: str,
    speed_kmh: float,
    distance_m: float,
    blur: dict[str, Any],
):
    """Draw one isolated acquisition/classification/tracking stage.

    Each stage video spans the complete approach. Before its milestone the
    banner says WAITING; afterwards it retains the measured milestone while
    only drawing current-frame image evidence (never a stale evaluation box).
    """
    import cv2

    output = frame.copy()
    title = STAGE_VIDEO_TITLES[stage]
    active = False
    label = title
    bbox = None
    color = (0, 210, 255)

    if stage == "first_candidate":
        active = candidate is not None
        bbox = None if candidate is None else (
            candidate["bbox_xyxy"] if isinstance(candidate, dict)
            else candidate.bbox_xyxy
        )
        label = "UNKNOWN_CANDIDATE"
    elif stage == "confirmed_acquisition":
        active = candidate is not None and bool(
            candidate["confirmed"] if isinstance(candidate, dict)
            else candidate.confirmed
        )
        bbox = None if not active else (
            candidate["bbox_xyxy"] if isinstance(candidate, dict)
            else candidate.bbox_xyxy
        )
        label = "CONFIRMED UNKNOWN_CANDIDATE"
    elif stage == "first_classification":
        active = selected is not None
        bbox = None if selected is None else selected["xyxy"]
        label = (
            "CLASSIFICATION"
            if selected is None
            else f"{selected['class_name']} {selected['confidence']:.2f}"
        )
        color = (0, 255, 0)
    elif stage == "stable_classification":
        active = bool(track["classification_stable"])
        bbox = track["track_bbox_xyxy"] if active else None
        class_name = (
            milestone.get("classification_label", "shahed")
            if milestone is not None else "shahed"
        )
        label = f"STABLE CLASS: {class_name}"
        color = (0, 255, 0)
    elif stage == "confirmed_track":
        active = bool(track["track_confirmed"])
        bbox = track["track_bbox_xyxy"] if active else None
        label = "CONFIRMED TRACK"
        color = (255, 150, 70)
    elif stage == "stable_track":
        active = bool(track["track_stable"])
        bbox = track["track_bbox_xyxy"] if active else None
        label = "STABLE TRACK"
        color = (255, 80, 210)
    else:
        raise ValueError(f"Unknown stage video: {stage}")

    if bbox is not None:
        x1, y1, x2, y2 = (round(value) for value in bbox)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            output, label, (max(0, x1), max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )

    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], 132), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.76, output, 0.24, 0.0, output)
    milestone_text = "WAITING FOR MILESTONE"
    if milestone is not None:
        milestone_text = (
            f"REACHED @ {milestone['distance_m']:.1f} m, "
            f"frame {milestone['frame_id']}"
        )
        if stage == "first_classification":
            milestone_text += (
                f", label={milestone.get('classification_label', 'unknown')}"
            )
    lines = (
        f"{sensor_name.upper()} | {title} | {'ACTIVE' if active else 'INACTIVE'}",
        milestone_text,
        f"distance={distance_m:.1f} m | speed={speed_kmh:g} km/h | "
        f"exposure=1/{blur['exposure_denominator']:.0f}s | "
        f"blur={blur['estimated_blur_extent_px']:.2f}px",
    )
    for index, line in enumerate(lines):
        cv2.putText(
            output, line, (18, 32 + index * 38), cv2.FONT_HERSHEY_SIMPLEX,
            0.67 if index == 0 else 0.58,
            color if index == 0 and active else (255, 255, 255),
            2 if index == 0 else 1, cv2.LINE_AA,
        )
    return output


def _render_sensor_video_products(
    directory: Path,
    camera: dict[str, Any],
    states: dict[str, dict[str, Any]],
    speed_kmh: float,
) -> None:
    """Create all annotated products sequentially after the live simulation.

    Running fourteen 4K encoders beside Gazebo starves rendering. The live
    loop therefore writes one bounded source stream per sensor, and this pass
    creates one output at a time without changing any detection result.
    """
    import cv2

    sensor_records: dict[str, list[dict[str, Any]]] = {
        name: [] for name in camera["sensors"]
    }
    with (directory / "frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            observation = json.loads(line)
            for name, record in observation["sensors"].items():
                sensor_records[name].append(record)

    for name, sensor in camera["sensors"].items():
        source_path = directory / f".{name}_source.mp4"
        records = sensor_records[name]
        if not source_path.is_file() or not records:
            raise RuntimeError(f"Missing source frames for {name}")
        products = [*STAGE_VIDEO_TITLES, "all_stages"]
        for product in products:
            capture = cv2.VideoCapture(str(source_path))
            if not capture.isOpened():
                raise RuntimeError(f"Could not read temporary source video: {source_path}")
            output_path = directory / f"{name}_{product}.mp4"
            video = Video(
                output_path, float(sensor["fps"]),
                (int(sensor["width"]), int(sensor["height"])),
            )
            rendered_count = 0
            try:
                for record in records:
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(
                            f"Temporary {name} video ended after {rendered_count} frames; "
                            f"expected {len(records)}"
                        )
                    candidate = record["candidate"]
                    selected = record["selected_classification"]
                    track = record["track"]
                    blur = record["motion_blur"]
                    if product == "all_stages":
                        lines = [
                            f"{name.upper()} speed={speed_kmh:g} km/h "
                            f"distance={record['distance_m']:.1f} m",
                            f"candidate={'YES' if candidate else 'NO'} "
                            f"confirmed={'YES' if candidate and candidate['confirmed'] else 'NO'}",
                            f"classified={selected['class_name'] if selected else 'NO'} "
                            f"stable_class={track['classification_stable']}",
                            f"track_confirmed={track['track_confirmed']} "
                            f"stable_track={track['track_stable']} "
                            f"misses={track['track_missed_frames']}",
                            f"exposure=1/{blur['exposure_denominator']:.0f}s "
                            f"blur={blur['estimated_blur_extent_px']:.2f}px "
                            f"latency={record['end_to_end_latency_ms']:.1f}ms",
                        ]
                        annotated = _draw_pipeline(
                            image, candidate, record["classification_boxes"],
                            selected, track, lines,
                        )
                    else:
                        annotated = _draw_stage_video(
                            image, product, candidate, selected,
                            record["selected_target_classification"], track,
                            states[name]["events"][product], name, speed_kmh,
                            float(record["distance_m"]), blur,
                        )
                    video.write(annotated)
                    rendered_count += 1
            finally:
                video.close()
                capture.release()
        source_path.unlink()


def run_case_continuous(
    directory: Path,
    speed_kmh: float,
    config: dict,
    model,
    class_id: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Run the image-only staged pipeline while Gazebo moves continuously."""
    import cv2
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    benchmark = config["benchmark"]
    motion = config["motion"]
    detector = config["detector"]
    acquisition_config = config["acquisition"]
    output_config = config["output"]
    speed_mps = float(speed_kmh) / 3.6
    direction_world = motion["direction_world"]
    direction_norm = math.sqrt(sum(float(value) ** 2 for value in direction_world))
    direction_world = [float(value) / direction_norm for value in direction_world]

    camera = build_world(directory / "world.sdf", config)
    (directory / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")
    sensor_names = tuple(camera["sensors"])
    bridge_config = []
    for sensor in camera["sensors"].values():
        bridge_config.extend(
            [
                {
                    "ros_topic_name": sensor["image_topic"],
                    "gz_topic_name": sensor["image_topic"],
                    "ros_type_name": "sensor_msgs/msg/Image",
                    "gz_type_name": "gz.msgs.Image",
                    "direction": "GZ_TO_ROS",
                    "qos_profile": "SENSOR_DATA",
                },
                {
                    "ros_topic_name": sensor["camera_info_topic"],
                    "gz_topic_name": sensor["camera_info_topic"],
                    "ros_type_name": "sensor_msgs/msg/CameraInfo",
                    "gz_type_name": "gz.msgs.CameraInfo",
                    "direction": "GZ_TO_ROS",
                    "qos_profile": "SENSOR_DATA",
                },
            ]
        )
    ros_velocity_topic = "/shahed_benchmark/observer/cmd_vel"
    bridge_config.extend(
        [
            {
                "ros_topic_name": ros_velocity_topic,
                "gz_topic_name": camera["velocity_command_topic"],
                "ros_type_name": "geometry_msgs/msg/Twist",
                "gz_type_name": "gz.msgs.Twist",
                "direction": "ROS_TO_GZ",
            },
            {
                "ros_topic_name": camera["odometry_topic"],
                "gz_topic_name": camera["odometry_topic"],
                "ros_type_name": "nav_msgs/msg/Odometry",
                "gz_type_name": "gz.msgs.Odometry",
                "direction": "GZ_TO_ROS",
            },
        ]
    )
    bridge_path = directory / "bridge.yaml"
    bridge_path.write_text(yaml.safe_dump(bridge_config), encoding="utf-8")

    token = uuid.uuid4().hex
    domain_id = 80 + int(token[:6], 16) % 100
    environment = dict(
        os.environ,
        GZ_PARTITION="shahed_detection_" + token,
        ROS_DOMAIN_ID=str(domain_id),
    )
    processes: list[subprocess.Popen] = []
    client = None
    videos: dict[str, Video] = {}
    queue_size = int(benchmark["frame_queue_size"])
    frame_queues = {name: deque(maxlen=queue_size) for name in sensor_names}
    queue_locks = {name: threading.Lock() for name in sensor_names}
    camera_infos: dict[str, list[Any]] = {name: [] for name in sensor_names}
    odometry: deque[dict[str, float]] = deque(maxlen=512)
    odometry_lock = threading.Lock()
    motion_started = threading.Event()
    motion_limit_reached = threading.Event()
    receivers = {
        name: {"received": 0, "overflow_drops": 0, "processing_drops": 0}
        for name in sensor_names
    }
    received_stamps: dict[str, list[float]] = {name: [] for name in sensor_names}
    states: dict[str, dict[str, Any]] = {}
    for name in sensor_names:
        states[name] = {
            "acquisition": EarlyAcquisition(acquisition_config),
            "tracker": ClassificationTracker(config["classification"], config["tracking"]),
            "events": {
                "first_candidate": None,
                "confirmed_acquisition": None,
                "first_classification": None,
                "stable_classification": None,
                "confirmed_track": None,
                "stable_track": None,
            },
            "processed": 0,
            "classified": 0,
            "classification_enabled": False,
            "last_track": None,
            "sim_stamps": [],
            "frame_age_ms": [],
            "end_to_end_ms": [],
            "pipeline_ms": [],
            "inference_ms": [],
            "last_stamp": -1.0,
        }
    final_observation = None
    final_radar = None
    reason = "unknown"
    motion_start_stamp = None
    executor = None
    executor_thread = None

    rclpy.init(domain_id=domain_id)
    node = Node("shahed_detection_continuous_pipeline")
    converter = CvBridge()
    subscriptions = []
    velocity_publisher = node.create_publisher(Twist, ros_velocity_topic, 1)
    stop_command = Twist()

    def image_callback(name: str):
        def callback(message) -> None:
            with queue_locks[name]:
                receiver = receivers[name]
                receiver["received"] += 1
                received_stamps[name].append(_message_stamp(message))
                if len(frame_queues[name]) == queue_size:
                    receiver["overflow_drops"] += 1
                frame_queues[name].append((message, time.monotonic()))
        return callback

    def camera_info_callback(name: str):
        def callback(message) -> None:
            with queue_locks[name]:
                camera_infos[name].append(message)
        return callback

    for name, sensor in camera["sensors"].items():
        subscriptions.append(
            node.create_subscription(
                Image, sensor["image_topic"], image_callback(name), qos_profile_sensor_data
            )
        )
        subscriptions.append(
            node.create_subscription(
                CameraInfo, sensor["camera_info_topic"], camera_info_callback(name),
                qos_profile_sensor_data,
            )
        )

    def odometry_callback(message: Odometry) -> None:
        stamp = _message_stamp(message)
        position = message.pose.pose.position
        with odometry_lock:
            odometry.append(
                {"stamp": stamp, "x": position.x, "y": position.y, "z": position.z}
            )
        if (
            motion_started.is_set()
            and not motion_limit_reached.is_set()
            and float(benchmark["start_distance_m"]) - position.x
            <= float(benchmark["minimum_distance_m"])
        ):
            # This odometry is used only to enforce the requested evaluation
            # boundary. It never enters acquisition, classification or tracking.
            velocity_publisher.publish(stop_command)
            motion_limit_reached.set()

    subscriptions.append(
        node.create_subscription(
            Odometry, camera["odometry_topic"], odometry_callback, qos_profile_sensor_data
        )
    )
    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    executor_thread = threading.Thread(
        target=executor.spin, name="shahed_ros_executor", daemon=True
    )
    executor_thread.start()

    def service(endpoint: str, kind: str, request: str) -> None:
        if client is None:
            raise RuntimeError("Gazebo service helper is unavailable")
        client.call(endpoint, kind, request)

    def closest_pose(stamp: float) -> dict[str, float] | None:
        with odometry_lock:
            poses = list(odometry)
        if not poses:
            return None
        return min(poses, key=lambda item: abs(item["stamp"] - stamp))

    def all_sensors_have_frames() -> bool:
        for name in sensor_names:
            with queue_locks[name]:
                if not frame_queues[name]:
                    return False
        return True

    def all_sensors_initialized() -> bool:
        for name in sensor_names:
            with queue_locks[name]:
                if not frame_queues[name] or not camera_infos[name]:
                    return False
        return True

    def take_latest_frame(name: str):
        with queue_locks[name]:
            queue = frame_queues[name]
            skipped = max(0, len(queue) - 1)
            message, received_wall = queue[-1]
            queue.clear()
        return message, received_wall, skipped

    def latest_received_sensor_stamp(default: float) -> float:
        latest = []
        for name in sensor_names:
            with queue_locks[name]:
                if received_stamps[name]:
                    latest.append(received_stamps[name][-1])
        return max(latest, default=default)

    def evaluation(frame_id: int, stamp: float) -> dict[str, Any]:
        # This data is added after acquisition/classification/tracking and is
        # never passed back into those stages.
        pose = closest_pose(stamp)
        elapsed = max(0.0, stamp - float(motion_start_stamp or stamp))
        analytic_x = speed_mps * direction_world[0] * elapsed
        observer_x = analytic_x if pose is None else pose["x"]
        return {
            "frame_id": frame_id,
            "render_timestamp_s": stamp,
            "flight_time_s": elapsed,
            "observer_x_m": observer_x,
            "observer_pose_source": "commanded_trajectory" if pose is None else "gazebo_odometry",
            "target_x_m": float(benchmark["start_distance_m"]),
            "distance_m": float(benchmark["start_distance_m"]) - observer_x,
            "speed_kmh": speed_kmh,
        }

    def event_record(
        evaluation_data: dict[str, Any], bbox: list[float], sensor_name: str,
        confidence: float | None, blur: dict[str, Any], frame_age_ms: float,
        end_to_end_ms: float,
    ) -> dict[str, Any]:
        width = max(0.0, bbox[2] - bbox[0])
        height = max(0.0, bbox[3] - bbox[1])
        return {
            **evaluation_data,
            "sensor": sensor_name,
            "bbox_xyxy": [float(value) for value in bbox],
            "object_width_px": width,
            "object_height_px": height,
            "object_area_px2": width * height,
            "confidence": confidence,
            "frame_age_ms": frame_age_ms,
            "end_to_end_latency_ms": end_to_end_ms,
            "exposure_s": blur["exposure_s"],
            "exposure_denominator": blur["exposure_denominator"],
            "estimated_blur_extent_px": blur["estimated_blur_extent_px"],
        }

    def stable_stop() -> bool:
        stable = [states[name]["tracker"].track_stable for name in sensor_names]
        if benchmark["stop_policy"] == "all_sensors_stable_track":
            return all(stable)
        return any(stable)

    try:
        with (directory / "gazebo.log").open("w", encoding="utf-8") as gazebo_log, (
            directory / "frames.jsonl"
        ).open("w", encoding="utf-8") as records:
            try:
                subprocess.run(
                    ["bash", str(ROOT / "scripts/build_gazebo_service_client.sh")], check=True
                )
                client = GazeboServiceClient(
                    ROOT / ".cache/bin/gazebo_service_client", environment, gazebo_log
                )
                gazebo_command = ["gz", "sim", "-s"]
                if config["rendering"]["headless"]:
                    gazebo_command.append("--headless-rendering")
                gazebo_command.append(str(directory / "world.sdf"))
                commands = (
                    gazebo_command,
                    [
                        "ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args",
                        "-p", "config_file:=" + str(bridge_path),
                    ],
                )
                for command in commands:
                    processes.append(
                        subprocess.Popen(
                            command, env=environment, stdout=gazebo_log, stderr=gazebo_log,
                            start_new_session=True,
                        )
                    )
                deadline = time.monotonic() + timeout_s
                required_service = f"/world/{WORLD_NAME}/set_pose"
                while required_service not in client.services():
                    if time.monotonic() >= deadline or any(
                        process.poll() is not None for process in processes
                    ):
                        raise RuntimeError("Gazebo startup failed; see gazebo.log")
                    time.sleep(0.1)

                # Let sensors initialize while the observer is stationary.
                # Do not queue Gazebo multi-step commands: a pending command
                # can restore the paused state after the actual flight starts.
                service("control", "WorldControl", "pause: false")
                initialization_deadline = time.monotonic() + timeout_s
                while not all_sensors_initialized():
                    time.sleep(0.01)
                    if any(process.poll() is not None for process in processes):
                        raise RuntimeError("Gazebo or ROS bridge exited during startup")
                    if time.monotonic() >= initialization_deadline:
                        raise RuntimeError("RGB camera did not initialize in time")
                service("control", "WorldControl", "pause: true")
                time.sleep(0.1)

                camera["verified_camera_matrices"] = {}
                for name in sensor_names:
                    sensor = camera["sensors"][name]
                    with queue_locks[name]:
                        info = camera_infos[name][-1]
                    if (info.width, info.height) != (sensor["width"], sensor["height"]):
                        raise RuntimeError(
                            f"Unexpected {name} CameraInfo resolution: {info.width}x{info.height}"
                        )
                    if not math.isclose(info.k[0], sensor["focal_length_px"], abs_tol=1.0):
                        raise RuntimeError(
                            f"{name} focal length mismatch: requested "
                            f"{sensor['focal_length_px']}, got {info.k[0]}"
                        )
                    camera["verified_camera_matrices"][name] = list(info.k)
                # Snapshot a synchronized, stationary batch before unpausing.
                # This guarantees that every output starts at the configured
                # distance rather than at the first frame processed later.
                initial_frame_batch = {
                    name: take_latest_frame(name) for name in sensor_names
                }
                startup_sensor_stamps = [
                    _message_stamp(initial_frame_batch[name][0])
                    for name in sensor_names
                ]
                (directory / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")

                for name in sensor_names:
                    sensor = camera["sensors"][name]
                    videos[f"{name}:source"] = Video(
                        directory / f".{name}_source.mp4",
                        float(sensor["fps"]), (sensor["width"], sensor["height"]),
                    )
                videos["radar"] = Video(
                    directory / "radar_topdown.mp4", float(output_config["video_fps"]),
                    (int(output_config["radar_width"]), int(output_config["radar_height"])),
                )

                command = Twist()
                command.linear.x = speed_mps * direction_world[0]
                command.linear.y = speed_mps * direction_world[1]
                command.linear.z = speed_mps * direction_world[2]
                for _ in range(8):
                    velocity_publisher.publish(command)
                    time.sleep(0.03)
                startup_stamps = list(startup_sensor_stamps)
                with odometry_lock:
                    if odometry:
                        startup_stamps.append(odometry[-1]["stamp"])
                motion_start_stamp = max(startup_stamps, default=0.0)
                motion_started.set()
                service("control", "WorldControl", "pause: false")

                maximum_frames = int(benchmark["maximum_frames_per_case"])
                cycle_id = 0
                while cycle_id < maximum_frames:
                    if cycle_id == 0:
                        frame_batch = initial_frame_batch
                    else:
                        wait_deadline = time.monotonic() + timeout_s
                        while not all_sensors_have_frames():
                            time.sleep(0.01)
                            if any(process.poll() is not None for process in processes):
                                raise RuntimeError(
                                    "Gazebo or ROS bridge exited; see gazebo.log"
                                )
                            if time.monotonic() >= wait_deadline:
                                diagnostics = {}
                                for sensor_name in sensor_names:
                                    with queue_locks[sensor_name]:
                                        diagnostics[sensor_name] = {
                                            **receivers[sensor_name],
                                            "queued": len(frame_queues[sensor_name]),
                                            "last_stamp": (
                                                received_stamps[sensor_name][-1]
                                                if received_stamps[sensor_name] else None
                                            ),
                                        }
                                raise RuntimeError(
                                    "Timed out waiting for continuous camera frames; "
                                    f"executor_alive={executor_thread.is_alive()}; "
                                    f"motion_limit_reached={motion_limit_reached.is_set()}; "
                                    f"sensors={diagnostics}"
                                )
                        frame_batch = {
                            name: take_latest_frame(name) for name in sensor_names
                        }

                    observation = {
                        "cycle_id": cycle_id,
                        "speed_kmh": speed_kmh,
                        "continuous_motion": True,
                        "sensors": {},
                    }
                    for name in sensor_names:
                        sensor = camera["sensors"][name]
                        message, received_wall, skipped = frame_batch[name]
                        receivers[name]["processing_drops"] += skipped
                        stamp = _message_stamp(message)
                        if stamp <= states[name]["last_stamp"]:
                            continue
                        states[name]["last_stamp"] = stamp
                        states[name]["sim_stamps"].append(stamp)
                        processing_started = time.monotonic()
                        application_queue_age_ms = 1000.0 * (
                            processing_started - received_wall
                        )
                        latest_seen_stamp = latest_received_sensor_stamp(stamp)
                        frame_age_ms = 1000.0 * max(0.0, latest_seen_stamp - stamp)
                        rendered = converter.imgmsg_to_cv2(message, "bgr8")
                        if rendered.shape[:2] != (sensor["height"], sensor["width"]):
                            raise RuntimeError(f"Unexpected {name} image shape: {rendered.shape}")
                        image = rendered
                        elapsed = max(0.0, stamp - float(motion_start_stamp))
                        sensor_range = max(
                            float(benchmark["minimum_distance_m"]),
                            float(benchmark["start_distance_m"])
                            - speed_mps * direction_world[0] * elapsed,
                        )
                        image, blur = apply_motion_blur(
                            image,
                            speed_mps=speed_mps,
                            direction_camera=motion["direction_camera"],
                            exposure_s=float(motion["exposure_s"]),
                            focal_length_px=float(sensor["focal_length_px"]),
                            range_m=sensor_range,
                            samples=int(motion["blur_samples"]),
                        )
                        state = states[name]
                        candidate = state["acquisition"].update(image, state["processed"])
                        if candidate is not None and candidate.confirmed:
                            # Early acquisition opens the classification gate;
                            # it must not close again when a nearby target grows
                            # beyond the tiny-blob limits.
                            state["classification_enabled"] = True
                        boxes: list[dict[str, Any]] = []
                        selected = None
                        inference_ms = None
                        roi_source = None
                        if state["classification_enabled"]:
                            source = image
                            origin = (0, 0)
                            if acquisition_config["roi_enabled"]:
                                if (
                                    state["last_track"] is not None
                                    and state["last_track"].get("track_bbox_xyxy") is not None
                                ):
                                    track_box = state["last_track"]["track_bbox_xyxy"]
                                    tracked_dimension = max(
                                        track_box[2] - track_box[0],
                                        track_box[3] - track_box[1],
                                    )
                                    base_roi_size = int(
                                        acquisition_config["roi_size_px"]
                                    )
                                    if (
                                        tracked_dimension >= base_roi_size / 4.0
                                        or int(
                                            state["last_track"].get(
                                                "track_missed_frames", 0
                                            )
                                        ) > 0
                                    ):
                                        # At close range the target expands
                                        # faster than a constant-size ROI. Keep
                                        # full context and avoid clipping it.
                                        roi_source = "full_frame_close_range"
                                    else:
                                        dynamic_roi_size = max(
                                            base_roi_size,
                                            math.ceil(4.0 * tracked_dimension),
                                        )
                                        source, origin = crop_box_roi(
                                            image,
                                            track_box,
                                            dynamic_roi_size,
                                        )
                                        roi_source = "predicted_track"
                                elif candidate is not None and candidate.confirmed:
                                    source, origin = crop_candidate_roi(
                                        image, candidate,
                                        int(acquisition_config["roi_size_px"]),
                                    )
                                    roi_source = "confirmed_candidate"
                                else:
                                    roi_source = "full_frame_fallback"
                            else:
                                roi_source = "full_frame"
                            inference_started = time.perf_counter()
                            prediction = model.predict(
                                source=source,
                                imgsz=int(detector["inference_size"]),
                                conf=float(detector["confidence_threshold"]),
                                iou=float(detector["iou_threshold"]),
                                device=str(detector["device"]),
                                verbose=False,
                            )[0]
                            inference_ms = 1000.0 * (time.perf_counter() - inference_started)
                            state["inference_ms"].append(inference_ms)
                            state["classified"] += 1
                            if prediction.boxes is not None:
                                boxes = [
                                    {
                                        "xyxy": translate_box(
                                            [float(value) for value in xyxy], origin
                                        ),
                                        "confidence": float(confidence),
                                        "class_id": int(predicted_class),
                                        "class_name": str(model.names[int(predicted_class)]),
                                    }
                                    for xyxy, confidence, predicted_class in zip(
                                        prediction.boxes.xyxy.tolist(),
                                        prediction.boxes.conf.tolist(),
                                        prediction.boxes.cls.tolist(),
                                    )
                                ]
                            selected = max(
                                boxes, key=lambda box: box["confidence"], default=None
                            )
                        positive_selected = max(
                            (box for box in boxes if box["class_id"] == class_id),
                            key=lambda box: box["confidence"], default=None,
                        )
                        track = state["tracker"].update(
                            candidate,
                            None if positive_selected is None else positive_selected["xyxy"],
                        )
                        state["last_track"] = track
                        processing_finished = time.monotonic()
                        pipeline_ms = 1000.0 * (processing_finished - processing_started)
                        end_to_end_ms = 1000.0 * (processing_finished - received_wall)
                        state["frame_age_ms"].append(frame_age_ms)
                        state["pipeline_ms"].append(pipeline_ms)
                        state["end_to_end_ms"].append(end_to_end_ms)
                        evaluation_data = evaluation(state["processed"], stamp)

                        transitions = (
                            ("first_candidate", candidate is not None,
                             None if candidate is None else candidate.bbox_xyxy, None),
                            ("confirmed_acquisition", candidate is not None and candidate.confirmed,
                             None if candidate is None else candidate.bbox_xyxy, None),
                            ("first_classification", selected is not None,
                             None if selected is None else selected["xyxy"],
                             None if selected is None else selected["confidence"]),
                            ("stable_classification", track["classification_stable"],
                             track["track_bbox_xyxy"],
                             None if positive_selected is None else positive_selected["confidence"]),
                            ("confirmed_track", track["track_confirmed"],
                             track["track_bbox_xyxy"],
                             None if positive_selected is None else positive_selected["confidence"]),
                            ("stable_track", track["track_stable"],
                             track["track_bbox_xyxy"],
                             None if positive_selected is None else positive_selected["confidence"]),
                        )
                        for event_name, condition, bbox, confidence in transitions:
                            if condition and bbox is not None and state["events"][event_name] is None:
                                state["events"][event_name] = event_record(
                                    evaluation_data, bbox, name, confidence, blur,
                                    frame_age_ms, end_to_end_ms,
                                )
                                if event_name == "first_classification" and selected is not None:
                                    state["events"][event_name]["classification_label"] = selected[
                                        "class_name"
                                    ]
                                    state["events"][event_name]["classification_class_id"] = selected[
                                        "class_id"
                                    ]
                                elif event_name in {
                                    "stable_classification", "confirmed_track", "stable_track"
                                }:
                                    state["events"][event_name]["classification_label"] = str(
                                        model.names[class_id]
                                    )
                                print(
                                    f"speed={speed_kmh:g} sensor={name} stage={event_name} "
                                    f"distance={evaluation_data['distance_m']:.2f}m "
                                    f"frame={state['processed']}", flush=True,
                                )

                        videos[f"{name}:source"].write(image)
                        if bool(output_config.get("save_all_raw_frames", False)):
                            raw_directory = directory / f"{name}_raw_frames"
                            raw_directory.mkdir(exist_ok=True)
                            cv2.imwrite(
                                str(raw_directory / f"frame_{state['processed']:06d}.jpg"), image
                            )
                        sensor_record = {
                            **evaluation_data,
                            "candidate": None if candidate is None else candidate.to_dict(),
                            "classification_boxes": boxes,
                            "selected_classification": selected,
                            "selected_target_classification": positive_selected,
                            "classification_attempted": state["classification_enabled"],
                            "classification_roi_source": roi_source,
                            "track": track,
                            "sensor_fps_target": sensor["fps"],
                            "frame_age_ms": frame_age_ms,
                            "application_queue_age_ms": application_queue_age_ms,
                            "pipeline_latency_ms": pipeline_ms,
                            "end_to_end_latency_ms": end_to_end_ms,
                            "inference_ms": inference_ms,
                            "motion_blur": blur,
                            "dropped_frames": dict(receivers[name]),
                        }
                        observation["sensors"][name] = sensor_record
                        state["processed"] += 1

                    if not observation["sensors"]:
                        continue
                    primary = observation["sensors"].get("tele_rgb") or next(
                        iter(observation["sensors"].values())
                    )
                    radar_status = {
                        name: {
                            "detected": bool(record["selected_target_classification"]),
                            "consecutive_count": record["track"][
                                "classification_hits_in_window"
                            ],
                        }
                        for name, record in observation["sensors"].items()
                    }
                    final_radar = render_radar(
                        int(output_config["radar_width"]),
                        int(output_config["radar_height"]),
                        float(benchmark["start_distance_m"]),
                        float(primary["observer_x_m"]),
                        float(benchmark["start_distance_m"]),
                        speed_kmh,
                        float(primary["flight_time_s"]),
                        radar_status,
                        int(config["classification"]["stable_hits"]),
                    )
                    videos["radar"].write(final_radar)
                    records.write(json.dumps(observation, separators=(",", ":")) + "\n")
                    records.flush()
                    final_observation = observation
                    if (
                        benchmark["stop_policy"] != "minimum_distance_only"
                        and stable_stop()
                    ):
                        reason = benchmark["stop_policy"]
                        break
                    if float(primary["distance_m"]) <= float(benchmark["minimum_distance_m"]):
                        reason = "minimum_distance_reached"
                        break
                    cycle_id += 1
                else:
                    reason = "maximum_frames"
                service("control", "WorldControl", "pause: true")
            finally:
                if client is not None:
                    client.close()
                    client = None
                stop_processes(processes)
    finally:
        for video in videos.values():
            video.close()
        if executor is not None:
            executor.shutdown(timeout_sec=2.0)
        if executor_thread is not None:
            executor_thread.join(timeout=2.0)
        del subscriptions
        node.destroy_node()
        rclpy.shutdown()

    if final_radar is not None:
        radar_path = directory / "radar_final.png"
        if not cv2.imwrite(str(radar_path), final_radar):
            raise RuntimeError(f"Failed to write {radar_path}")

    _render_sensor_video_products(directory, camera, states, speed_kmh)

    sensor_results = {}
    for name in sensor_names:
        state = states[name]
        stamps = state["sim_stamps"]
        actual_fps = None
        if len(stamps) > 1 and stamps[-1] > stamps[0]:
            actual_fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        received = received_stamps[name]
        received_fps = None
        timestamp_gap_drops = 0
        if len(received) > 1 and received[-1] > received[0]:
            received_fps = (len(received) - 1) / (received[-1] - received[0])
            expected_period = 1.0 / float(camera["sensors"][name]["fps"])
            timestamp_gap_drops = sum(
                max(0, round((later - earlier) / expected_period) - 1)
                for earlier, later in zip(received, received[1:])
            )
        events = state["events"]
        sensor = camera["sensors"][name]
        terminal_record = (
            None if final_observation is None
            else final_observation["sensors"].get(name)
        )
        terminal_track = {} if terminal_record is None else terminal_record["track"]
        terminal_selected = (
            None if terminal_record is None
            else terminal_record["selected_classification"]
        )
        terminal_target = (
            None if terminal_record is None
            else terminal_record["selected_target_classification"]
        )
        sensor_results[name] = {
            "image_mode": sensor["mode"],
            "profile": sensor["profile"],
            "resolution": [sensor["width"], sensor["height"]],
            "target_fps": sensor["fps"],
            "actual_sensor_fps": received_fps,
            "actual_processed_fps": actual_fps,
            "horizontal_fov_deg": sensor["horizontal_fov_deg"],
            "exposure_s": motion["exposure_s"],
            "exposure_denominator": 1.0 / float(motion["exposure_s"]),
            "received_frames": receivers[name]["received"],
            "processed_frames": state["processed"],
            "classification_frames": state["classified"],
            "dropped_frames": {
                **receivers[name],
                "timestamp_gap_estimate": timestamp_gap_drops,
                "total": receivers[name]["overflow_drops"]
                + receivers[name]["processing_drops"] + timestamp_gap_drops,
            },
            "frame_age_ms": _metric_summary(state["frame_age_ms"]),
            "pipeline_latency_ms": _metric_summary(state["pipeline_ms"]),
            "end_to_end_latency_ms": _metric_summary(state["end_to_end_ms"]),
            "inference_ms": _metric_summary(state["inference_ms"]),
            "events": events,
            "first_candidate_distance_m": (
                None if events["first_candidate"] is None
                else events["first_candidate"]["distance_m"]
            ),
            "confirmed_acquisition_distance_m": (
                None if events["confirmed_acquisition"] is None
                else events["confirmed_acquisition"]["distance_m"]
            ),
            "first_classification_distance_m": (
                None if events["first_classification"] is None
                else events["first_classification"]["distance_m"]
            ),
            "stable_classification_distance_m": (
                None if events["stable_classification"] is None
                else events["stable_classification"]["distance_m"]
            ),
            "confirmed_track_distance_m": (
                None if events["confirmed_track"] is None
                else events["confirmed_track"]["distance_m"]
            ),
            "stable_track_distance_m": (
                None if events["stable_track"] is None
                else events["stable_track"]["distance_m"]
            ),
            "stable_track": events["stable_track"] is not None,
            "terminal_status": {
                "distance_m": (
                    None if terminal_record is None else terminal_record["distance_m"]
                ),
                "classification_attempted": bool(
                    terminal_record is not None
                    and terminal_record["classification_attempted"]
                ),
                "classification_label": (
                    None if terminal_selected is None
                    else terminal_selected["class_name"]
                ),
                "target_classified_this_frame": terminal_target is not None,
                "classification_stable": bool(
                    terminal_track.get("classification_stable", False)
                ),
                "stable_classification_label": (
                    str(model.names[class_id])
                    if terminal_track.get("classification_stable", False)
                    else None
                ),
                "track_active": bool(terminal_track.get("track_active", False)),
                "track_confirmed": bool(
                    terminal_track.get("track_confirmed", False)
                ),
                "track_stable": bool(terminal_track.get("track_stable", False)),
                "track_missed_frames": terminal_track.get("track_missed_frames"),
            },
            # Backwards-readable aliases for older result consumers.
            "first_detection": events["first_classification"],
            "confirmation_distance_m": (
                None if events["stable_classification"] is None
                else events["stable_classification"]["distance_m"]
            ),
            "video": f"{name}_all_stages.mp4",
            "videos": {
                **{
                    stage: f"{name}_{stage}.mp4"
                    for stage in STAGE_VIDEO_TITLES
                },
                "all_stages": f"{name}_all_stages.mp4",
            },
        }

    primary_end = None
    if final_observation is not None and final_observation["sensors"]:
        primary_end = final_observation["sensors"].get("tele_rgb") or next(
            iter(final_observation["sensors"].values())
        )
    result = {
        "speed_kmh": speed_kmh,
        "motion_direction_world": direction_world,
        "continuous_motion": True,
        "ground_truth_usage": "evaluation_only",
        "target_stationary": True,
        "target_x_m": float(benchmark["start_distance_m"]),
        "stop_policy": benchmark["stop_policy"],
        "yolo_imgsz": int(detector["inference_size"]),
        "termination_reason": reason,
        "confirmed": any(
            states[name]["events"]["stable_track"] is not None
            for name in sensor_names
        ),
        "stable_track_reached": any(
            states[name]["events"]["stable_track"] is not None
            for name in sensor_names
        ),
        "minimum_distance_reached": reason == "minimum_distance_reached",
        "sensors": sensor_results,
        "radar_video": "radar_topdown.mp4",
        "radar_final_image": "radar_final.png",
        "frames_processed": sum(state["processed"] for state in states.values()),
        "end_distance_m": (
            float(benchmark["start_distance_m"])
            if primary_end is None else primary_end["distance_m"]
        ),
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speeds-kmh", nargs="+", type=float)
    parser.add_argument(
        "--fovs-deg", nargs="+", type=float,
        help="Run an RGB tele-camera horizontal-FOV sweep",
    )
    parser.add_argument(
        "--rgb-resolutions", nargs="+", metavar="WIDTHxHEIGHT",
        help="RGB render-resolution sweep, e.g. 1920x1080 2560x1440 3840x2160",
    )
    parser.add_argument("--fps-values", nargs="+", type=float)
    parser.add_argument("--imgsz-values", nargs="+", type=int)
    parser.add_argument(
        "--exposure-denominators", nargs="+", type=float,
        help="Shutter denominators, e.g. 250 500 1000 2000",
    )
    parser.add_argument("--start-distance-m", type=float)
    parser.add_argument("--device")
    parser.add_argument(
        "--timeout", type=float, default=600.0,
        help="Maximum wall seconds without a new synchronized camera pair",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    if args.speeds_kmh:
        config["benchmark"]["speeds_kmh"] = args.speeds_kmh
    if args.start_distance_m is not None:
        config["benchmark"]["start_distance_m"] = finite_positive(
            args.start_distance_m, "start_distance_m"
        )
        for camera_config in config["cameras"].values():
            camera_config["far_clip_m"] = max(
                camera_config["far_clip_m"], args.start_distance_m * 1.2
            )
    fov_values: list[float | None] = [None]
    if args.fovs_deg:
        fov_values = []
        for value in args.fovs_deg:
            fov = finite_positive(value, "fovs_deg")
            if not GAZEBO_MINIMUM_HFOV_DEG <= fov < 120.0:
                raise ValueError(
                    "Every sweep FOV must be at least "
                    f"{GAZEBO_MINIMUM_HFOV_DEG:.3f} and below 120 degrees"
                )
            fov_values.append(fov)
        if len(fov_values) != len(set(fov_values)):
            raise ValueError("fovs_deg must contain distinct values")
    if args.device:
        config["detector"]["device"] = args.device
    resolution_values: list[tuple[int, int] | None] = [None]
    if args.rgb_resolutions:
        resolution_values = []
        for text in args.rgb_resolutions:
            match = re.fullmatch(r"(\d+)[xX](\d+)", text)
            if match is None:
                raise ValueError(f"Invalid RGB resolution: {text}")
            width, height = int(match.group(1)), int(match.group(2))
            if width < 320 or height < 256:
                raise ValueError(f"RGB resolution is too small: {text}")
            resolution_values.append((width, height))
    fps_values: list[float | None] = [None]
    if args.fps_values:
        fps_values = [finite_positive(value, "fps") for value in args.fps_values]
    imgsz_values: list[int | None] = [None]
    if args.imgsz_values:
        imgsz_values = [int(value) for value in args.imgsz_values]
        if any(value < 32 for value in imgsz_values):
            raise ValueError("Every YOLO imgsz must be at least 32")
    exposure_values: list[float | None] = [None]
    if args.exposure_denominators:
        exposure_values = [
            finite_positive(value, "exposure denominator")
            for value in args.exposure_denominators
        ]
    if args.smoke:
        config["benchmark"].update(
            minimum_distance_m=50.0,
            maximum_frames_per_case=100,
        )
        if args.start_distance_m is None:
            config["benchmark"]["start_distance_m"] = 300.0
        if not args.speeds_kmh:
            config["benchmark"]["speeds_kmh"] = [600.0]
        for camera_config in config["cameras"].values():
            camera_config["far_clip_m"] = max(
                500.0, float(config["benchmark"]["start_distance_m"]) * 1.2
            )
    if args.dry_run:
        dry_run = copy.deepcopy(config)
        dry_run["requested_sweeps"] = {
            "fovs_deg": fov_values,
            "rgb_resolutions": resolution_values,
            "fps_values": fps_values,
            "imgsz_values": imgsz_values,
            "exposure_denominators": exposure_values,
            "case_count": (
                len(fov_values) * len(resolution_values) * len(fps_values)
                * len(imgsz_values) * len(exposure_values)
                * len(config["benchmark"]["speeds_kmh"])
            ),
        }
        print(yaml.safe_dump(dry_run, sort_keys=False))
        return

    from ultralytics import YOLO

    model = YOLO(config["detector"]["weights"])
    expected_class = str(config["detector"]["class_name"])
    class_ids = [index for index, name in model.names.items() if name.casefold() == expected_class.casefold()]
    if len(class_ids) != 1:
        raise ValueError(f"Expected one '{expected_class}' class, got {model.names}")
    if 4 not in model.model.stride.tolist():
        raise ValueError("Long-range benchmark requires a P2/4 detector head")
    warmup_size = int(config["detector"]["inference_size"])
    import numpy as np

    model.predict(
        source=np.zeros((warmup_size, warmup_size, 3), dtype=np.uint8),
        imgsz=warmup_size,
        conf=float(config["detector"]["confidence_threshold"]),
        classes=class_ids,
        device=str(config["detector"]["device"]),
        verbose=False,
    )

    output = args.output or ROOT / "recordings" / (
        "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_file": str(args.config.resolve()),
        "configuration": config,
        "model_names": model.names,
        "selected_class_id": class_ids[0],
        "detector_stride": model.model.stride.tolist(),
        "purpose": (
            "early acquisition, candidate confirmation, classification, "
            "track confirmation and stable tracking"
        ),
        "sensor_modes": {"tele_rgb": "Gazebo RGB tele camera"},
        "requested_fov_sweep_deg": [value for value in fov_values if value is not None],
        "requested_rgb_resolutions": [value for value in resolution_values if value],
        "requested_fps_values": [value for value in fps_values if value is not None],
        "requested_imgsz_values": [value for value in imgsz_values if value is not None],
        "requested_exposure_denominators": [
            value for value in exposure_values if value is not None
        ],
        "ground_truth_usage": "evaluation_only",
        "videos_always_enabled": True,
        "sensor_video_products": [*STAGE_VIDEO_TITLES, "all_stages"],
        "approach_end_condition": (
            f"distance <= {config['benchmark']['minimum_distance_m']:g} m"
        ),
        "radar_source": "simulator ground truth",
        "collision_detection": False,
        "target_motion": "stationary",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    try:
        dimensions = product(
            fov_values,
            resolution_values,
            fps_values,
            imgsz_values,
            exposure_values,
            config["benchmark"]["speeds_kmh"],
        )
        for fov, resolution, fps, imgsz, exposure_denominator, speed_kmh in dimensions:
                case_config = copy.deepcopy(config)
                if fov is not None:
                    for camera_config in case_config["cameras"].values():
                        camera_config["horizontal_fov_deg"] = fov
                if resolution is not None:
                    case_config["cameras"]["tele_rgb"]["width"] = resolution[0]
                    case_config["cameras"]["tele_rgb"]["height"] = resolution[1]
                if fps is not None:
                    for camera_config in case_config["cameras"].values():
                        camera_config["fps"] = fps
                    case_config["benchmark"]["sample_rate_hz"] = fps
                    case_config["output"]["video_fps"] = fps
                if imgsz is not None:
                    case_config["detector"]["inference_size"] = imgsz
                if exposure_denominator is not None:
                    case_config["motion"]["exposure_s"] = 1.0 / exposure_denominator
                rgb = case_config["cameras"]["tele_rgb"]
                directory_name = (
                    f"speed_{speed_kmh:g}kmh_fov_{rgb['horizontal_fov_deg']:g}deg_"
                    f"res_{rgb['width']}x{rgb['height']}_fps_{rgb['fps']:g}_"
                    f"imgsz_{case_config['detector']['inference_size']}_"
                    f"exp_1-{1.0 / case_config['motion']['exposure_s']:.0f}"
                )
                case_directory = output / directory_name
                case_directory.mkdir()
                active_fovs = {
                    name: camera_config["horizontal_fov_deg"]
                    for name, camera_config in case_config["cameras"].items()
                }
                print(
                    f"Starting stationary-target case at {speed_kmh:g} km/h "
                    f"with FOVs {active_fovs}",
                    flush=True,
                )
                result = run_case_continuous(
                    case_directory,
                    float(speed_kmh),
                    case_config,
                    model,
                    class_ids[0],
                    args.timeout,
                )
                result["directory"] = case_directory.name
                results.append(result)
        with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            columns = [
                "speed_kmh", "rgb_resolution", "fps", "yolo_imgsz",
                "exposure_denominator", "tele_rgb_hfov_deg",
                "stable_track_reached", "termination_reason",
                "rgb_first_candidate_distance_m", "rgb_confirmed_acquisition_distance_m",
                "rgb_first_classification_distance_m", "rgb_stable_classification_distance_m",
                "rgb_confirmed_track_distance_m", "rgb_stable_track_distance_m",
                "frames_processed", "end_distance_m", "directory",
            ]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for result in results:
                writer.writerow({
                    "speed_kmh": result["speed_kmh"],
                    "tele_rgb_hfov_deg": result["sensors"]["tele_rgb"][
                        "horizontal_fov_deg"
                    ],
                    "rgb_resolution": "x".join(
                        str(value) for value in result["sensors"]["tele_rgb"]["resolution"]
                    ),
                    "fps": result["sensors"]["tele_rgb"]["target_fps"],
                    "yolo_imgsz": result["yolo_imgsz"],
                    "exposure_denominator": result["sensors"]["tele_rgb"][
                        "exposure_denominator"
                    ],
                    "stable_track_reached": result["stable_track_reached"],
                    "termination_reason": result["termination_reason"],
                    "rgb_first_candidate_distance_m": result["sensors"]["tele_rgb"]["first_candidate_distance_m"],
                    "rgb_confirmed_acquisition_distance_m": result["sensors"]["tele_rgb"]["confirmed_acquisition_distance_m"],
                    "rgb_first_classification_distance_m": result["sensors"]["tele_rgb"]["first_classification_distance_m"],
                    "rgb_stable_classification_distance_m": result["sensors"]["tele_rgb"]["stable_classification_distance_m"],
                    "rgb_confirmed_track_distance_m": result["sensors"]["tele_rgb"]["confirmed_track_distance_m"],
                    "rgb_stable_track_distance_m": result["sensors"]["tele_rgb"]["stable_track_distance_m"],
                    "frames_processed": result["frames_processed"],
                    "end_distance_m": result["end_distance_m"],
                    "directory": result["directory"],
                })
        summary = {
            "status": "complete",
            "all_cases_confirmed": all(result["confirmed"] for result in results),
            "case_count": len(results),
            "results": results,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
