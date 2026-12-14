from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_real_observer_has_typed_inputs_and_advisory_output_only():
    detection = (ROOT / "src/shahed_real_interfaces/msg/TargetDetection.msg").read_text()
    report = (ROOT / "src/shahed_real_interfaces/msg/TrackingReport.msg").read_text()
    assert "std_msgs/Header header" in detection
    assert "float32 inference_ms" in detection
    assert "closest_approach_distance_m" in report
    assert "TrackingReport" in (ROOT / "REAL_SYSTEM_SCOPE.md").read_text()

    scoped_files = list((ROOT / "src/real_observer").rglob("*"))
    source = "\n".join(path.read_text(errors="ignore") for path in scoped_files if path.is_file())
    forbidden = ("mavros", "offboard", "cmd_vel", "trajectory_setpoint", "vehicle_command")
    assert all(token not in source.casefold() for token in forbidden)
    assert "DISABLED_NOT_IMPLEMENTED" in source


def test_real_configuration_exposes_all_sensor_topics_and_timeouts():
    config = yaml.safe_load((ROOT / "configs/real/observer.yaml").read_text())["/**"][
        "ros__parameters"
    ]
    for key in (
        "image_topic", "camera_info_topic", "gimbal_topic", "radar_topic",
        "own_odometry_topic", "detection_topic", "report_topic",
        "radar_timeout_s", "odometry_timeout_s", "detection_timeout_s",
    ):
        assert key in config
    assert config["target_class_id"] == 2
    assert config["input_size"] == 640
    assert config["stable_detection_hits"] == 3
    assert config["stable_detection_window"] == 5


def test_simulation_replay_targets_same_real_topics():
    replay = (ROOT / "scripts/real/replay_simulation.py").read_text()
    config = (ROOT / "configs/real/observer.yaml").read_text()
    for topic in (
        "/camera/image_raw", "/camera/camera_info", "/camera/gimbal_rpy",
        "/radar/target_odometry", "/vehicle/odometry",
    ):
        assert topic in replay
        assert topic in config
