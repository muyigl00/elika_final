#!/usr/bin/env python3
"""Replay a Gazebo recording through the same passive ROS interfaces as hardware.

Ground truth is used only here to emulate radar and vehicle sensors. The observer
and detector receive ordinary ROS messages and contain no simulator access.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


class SimulationReplay(Node):
    def __init__(self, recording: Path, radar_noise_m: float, radar_hz: float) -> None:
        super().__init__("shahed_simulation_sensor_replay")
        self.rows = [json.loads(line) for line in (recording / "frames.jsonl").read_text().splitlines()]
        self.capture = cv2.VideoCapture(str(recording / "intercept_rgb.mp4"))
        if not self.capture.isOpened() or not self.rows:
            raise RuntimeError(f"invalid simulation recording: {recording}")
        self.bridge = CvBridge()
        self.rng = np.random.default_rng(7241)
        self.radar_noise_m = float(radar_noise_m)
        self.radar_period_s = 1.0 / float(radar_hz)
        self.last_radar_time = -math.inf
        self.image_pub = self.create_publisher(Image, "/camera/image_raw", 2)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 2)
        self.gimbal_pub = self.create_publisher(Vector3Stamped, "/camera/gimbal_rpy", 2)
        self.radar_pub = self.create_publisher(Odometry, "/radar/target_odometry", 10)
        self.own_pub = self.create_publisher(Odometry, "/vehicle/odometry", 10)

    @staticmethod
    def odometry(stamp, position, velocity, child: str) -> Odometry:
        message = Odometry()
        message.header.stamp = stamp
        message.header.frame_id = "map"
        message.child_frame_id = child
        message.pose.pose.position.x, message.pose.pose.position.y, message.pose.pose.position.z = position
        message.twist.twist.linear.x, message.twist.twist.linear.y, message.twist.twist.linear.z = velocity
        return message

    def publish_frame(self, index: int, frame) -> None:
        row = self.rows[index]
        stamp = self.get_clock().now().to_msg()
        image = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        image.header.stamp = stamp
        image.header.frame_id = "tele_camera"
        self.image_pub.publish(image)
        height, width = frame.shape[:2]
        focal = width / (2.0 * math.tan(math.radians(15.0) / 2.0))
        info = CameraInfo()
        info.header = image.header
        info.width, info.height = width, height
        info.k = [focal, 0.0, width / 2.0, 0.0, focal, height / 2.0, 0.0, 0.0, 1.0]
        self.info_pub.publish(info)
        gimbal = Vector3Stamped()
        gimbal.header = image.header
        gimbal.vector.y = math.radians(row["camera_pitch_deg"])
        gimbal.vector.z = math.radians(row["camera_yaw_deg"])
        self.gimbal_pub.publish(gimbal)
        speed = row["pursuer_speed_kmh"] / 3.6
        heading = math.radians(row["flight_heading_deg"])
        climb = math.radians(row["flight_climb_angle_deg"])
        own_velocity = [speed * math.cos(climb) * math.cos(heading),
                        speed * math.cos(climb) * math.sin(heading), speed * math.sin(climb)]
        self.own_pub.publish(self.odometry(
            stamp, row["pursuer_position_m"], own_velocity, "observer"))
        if row["sim_time_s"] - self.last_radar_time + 1e-9 >= self.radar_period_s:
            noisy = (np.asarray(row["target_position_m"], dtype=float)
                     + self.rng.normal(0.0, self.radar_noise_m, 3)).tolist()
            self.radar_pub.publish(self.odometry(
                stamp, noisy, row["target_velocity_mps"], "radar_target"))
            self.last_radar_time = row["sim_time_s"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--radar-noise-m", type=float, default=5.0)
    parser.add_argument("--radar-hz", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int,
                        help="Stop early for a deterministic HIL smoke test")
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args()
    if args.rate <= 0.0:
        raise ValueError("--rate must be positive")
    rclpy.init()
    node = SimulationReplay(args.recording.resolve(), args.radar_noise_m, args.radar_hz)
    try:
        if args.start_frame < 0 or args.start_frame >= len(node.rows):
            raise ValueError("--start-frame is outside the recording")
        node.capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        previous_sim_time = None
        end_frame = len(node.rows) if args.max_frames is None else min(
            len(node.rows), args.start_frame + args.max_frames
        )
        for index in range(args.start_frame, end_frame):
            row = node.rows[index]
            ok, frame = node.capture.read()
            if not ok:
                raise RuntimeError(f"video ended at frame {index}")
            if previous_sim_time is not None:
                delay = max(0.0, (row["sim_time_s"] - previous_sim_time) / args.rate)
                end = time.monotonic() + delay
                while rclpy.ok() and time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=min(0.01, end - time.monotonic()))
            node.publish_frame(index, frame)
            rclpy.spin_once(node, timeout_sec=0.0)
            previous_sim_time = row["sim_time_s"]
    finally:
        node.capture.release()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
