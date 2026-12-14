from pathlib import Path
import math
import sys
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import (
    STAGE_VIDEO_TITLES,
    Video,
    _draw_stage_video,
    flight_sample,
    load_config,
    render_radar,
    update_streak,
)
from acquisition_pipeline import (
    Candidate, ClassificationTracker, ConstantVelocityKalman2D,
    ConstantVelocityKalman3D, EarlyAcquisition, OpticalFlowPointTracker,
    apply_motion_blur,
)
from intercept_sim import (
    MissAbortMonitor, camera_detection_world_ray, camera_handoff_ready, debug_phase,
    load_intercept_config, maneuvering_target_state, optical_pitch_correction,
    optical_yaw_correction, predict_bounded_intercept_point, predict_intercept_point,
    smooth_angle_step, smooth_point, swept_sphere_box_contact, timing_summary,
)
from world_builder import build_intercept_world, build_world
from analyze_cam3576_projection import cam_latency_projection


def test_four_requested_speeds_and_stationary_target(tmp_path):
    config = load_config(ROOT / "configs/benchmark.yaml")
    assert config["benchmark"]["speeds_kmh"] == [600.0, 800.0, 1000.0, 1200.0]
    assert config["benchmark"]["start_distance_m"] == 2000.0
    assert config["benchmark"]["minimum_distance_m"] == 50.0
    assert config["benchmark"]["stop_policy"] == "minimum_distance_only"
    for speed in config["benchmark"]["speeds_kmh"]:
        start = config["benchmark"]["start_distance_m"]
        first = flight_sample(0, speed, 30.0, start)
        later = flight_sample(30, speed, 30.0, start)
        assert first["target_x_m"] == later["target_x_m"] == start
        assert later["observer_x_m"] == speed / 3.6
        assert later["distance_m"] == start - speed / 3.6


def test_three_consecutive_hits_and_reset():
    streak = []
    assert not update_streak(streak, {"frame": 1}, 3)
    assert not update_streak(streak, {"frame": 2}, 3)
    assert not update_streak(streak, None, 3)
    assert streak == []
    assert not update_streak(streak, {"frame": 4}, 3)
    assert not update_streak(streak, {"frame": 5}, 3)
    assert update_streak(streak, {"frame": 6}, 3)
    assert [item["frame"] for item in streak] == [4, 5, 6]


def test_debug_recording_phases_are_mutually_exclusive():
    assert debug_phase(False, "standby", False, False) == "standby"
    assert debug_phase(True, "radar", False, False) == "radar_guidance"
    assert debug_phase(True, "camera", False, False) == "camera_candidate"
    assert debug_phase(True, "camera", True, False) == "camera_yolo"
    assert debug_phase(True, "camera", True, True) == "camera_confirmed"


def test_timing_summary_reports_tail_latency():
    summary = timing_summary([1.0, 2.0, 3.0, 4.0, 20.0])
    assert summary == {
        "count": 5, "mean": 6.0, "p50": 3.0, "p95": 20.0, "maximum": 20.0,
    }
    assert timing_summary([])["count"] == 0


def test_cam3576_projection_keeps_search_and_tracking_separate():
    names = (
        "early_acquisition", "roi", "box_extract", "tracking",
        "kalman_guidance", "telemetry_logging", "yolo_preprocess",
        "yolo_postprocess",
    )
    profile = {"stages": {name: {"mean_ms": 1.0} for name in names}}
    projected = cam_latency_projection(profile, 60.0, {
        "npu_efficiency": 0.5, "cpu_scale": 2.0,
        "camera_io_ms": 1.0, "rknn_overhead_ms": 1.0,
    })
    assert projected["search_serial"]["projected_npu_ms"] == 20.0
    assert projected["search_serial"]["projected_cpu_ms"] == 16.0
    assert projected["tracking"]["projected_cpu_ms"] == 14.0
    assert projected["tracking"]["projected_total_ms"] == 36.0
    assert projected["search_async"]["acquisition_worker_ms"] == 3.0
    assert projected["search_async"]["projected_total_ms"] == 36.0


def test_generated_world_has_static_target_and_continuous_observer(tmp_path):
    config = load_config(ROOT / "configs/benchmark.yaml")
    path = tmp_path / "world.sdf"
    camera = build_world(path, config)
    root = ET.parse(path)
    assert camera["render_engine"] == "ogre2"
    assert camera["headless_rendering"] is True
    assert root.findtext(".//plugin[@name='gz::sim::systems::Sensors']/render_engine") == "ogre2"
    target = root.find(".//model[@name='stationary_shahed']")
    assert target is not None
    assert target.findtext("static") == "true"
    assert float(target.findtext("pose").split()[0]) == 2000.0
    assert not root.findall(".//sensor[@type='contact']")
    observer = root.find(".//model[@name='observer_camera']")
    assert observer is not None
    assert observer.findtext("static") == "false"
    assert observer.findtext("link/gravity") == "false"
    plugins = {plugin.get("name") for plugin in observer.findall("plugin")}
    assert "gz::sim::systems::VelocityControl" in plugins
    assert "gz::sim::systems::OdometryPublisher" in plugins
    assert camera["velocity_command_topic"] == "/model/observer_camera/cmd_vel"
    assert camera["odometry_topic"] == "/shahed_benchmark/observer/odometry"
    assert set(camera["sensors"]) == {"tele_rgb"}
    assert camera["sensors"]["tele_rgb"]["width"] == 3840
    assert camera["sensors"]["tele_rgb"]["height"] == 2160
    assert camera["sensors"]["tele_rgb"]["horizontal_fov_deg"] == 18.0
    assert config["detector"]["inference_size"] == 640
    sensors = root.findall(".//model[@name='observer_camera']//sensor[@type='camera']")
    assert {sensor.get("name") for sensor in sensors} == {"tele_rgb_camera"}
    by_name = {sensor.get("name"): sensor for sensor in sensors}
    assert by_name["tele_rgb_camera"].findtext("camera/image/width") == "3840"
    assert by_name["tele_rgb_camera"].findtext("camera/image/height") == "2160"


def test_radar_output_has_requested_shape():
    import numpy as np

    radar = render_radar(
        640, 360, 10000.0, 2500.0, 10000.0, 600.0, 45.0,
        {"tele_rgb": {"detected": True, "consecutive_count": 2}},
        3,
    )
    assert radar.shape == (360, 640, 3)


def test_one_pixel_candidate_requires_temporal_confirmation():
    import numpy as np

    acquisition = EarlyAcquisition({
        "difference_threshold": 5,
        "min_blob_area_px": 1,
        "max_blob_area_px": 8,
        "max_blob_dimension_px": 4,
        "association_radius_px": 5,
        "confirmation_hits": 3,
        "confirmation_window": 4,
        "max_missed_frames": 1,
        "background_alpha": 0.02,
    })
    frames = []
    for x in (None, 10, 11, 12):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        if x is not None:
            frame[30, x] = 255
        frames.append(frame)
    assert acquisition.update(frames[0], 0) is None
    assert not acquisition.update(frames[1], 1).confirmed
    assert not acquisition.update(frames[2], 2).confirmed
    candidate = acquisition.update(frames[3], 3)
    assert candidate.confirmed
    assert candidate.hits_in_window == 3


def test_optical_flow_point_tracker_follows_camera_pixels():
    import cv2
    import numpy as np

    first = np.zeros((96, 96, 3), dtype=np.uint8)
    cv2.rectangle(first, (42, 42), (50, 50), (255, 255, 255), -1)
    cv2.line(first, (42, 42), (50, 50), (0, 0, 0), 1)
    transform = np.float32([[1, 0, 3], [0, 1, 2]])
    second = cv2.warpAffine(first, transform, (96, 96))
    tracker = OpticalFlowPointTracker(max_error=100.0)
    tracker.initialize(first, [46.0, 46.0])
    measurement = tracker.update(second)
    assert measurement is not None
    assert math.isclose(measurement["center_xy"][0], 49.0, abs_tol=0.5)
    assert math.isclose(measurement["center_xy"][1], 48.0, abs_tol=0.5)
    assert measurement["forward_backward_error_px"] < 0.5


def test_acquisition_grana_center_roi_interval_and_full_frame_coordinates():
    import numpy as np

    acquisition = EarlyAcquisition({
        "opencv_threads": 2,
        "connected_components_algorithm": "grana",
        "roi_size_px": 64,
        "processing_interval_frames": 3,
        "background_update_interval": 1,
        "difference_threshold": 5,
        "min_blob_area_px": 1,
        "max_blob_area_px": 8,
        "max_blob_dimension_px": 4,
        "association_radius_px": 5,
        "confirmation_hits": 1,
        "confirmation_window": 2,
        "max_missed_frames": 1,
        "background_alpha": 0.02,
    })
    empty = np.zeros((128, 128, 3), dtype=np.uint8)
    moving = empty.copy()
    moving[70, 60] = 255
    assert acquisition.update(empty, 0) is None
    assert acquisition.update(moving, 1) is None  # interval skip
    candidate = acquisition.update(moving, 3)
    assert candidate is not None
    assert candidate.center_xy == [60.0, 70.0]
    assert candidate.bbox_xyxy == [60.0, 70.0, 61.0, 71.0]


def test_classification_tracking_survives_yolo_misses():
    classification = {"stable_hits": 2, "stability_window": 3}
    tracking = {
        "confirmation_hits": 2,
        "confirmation_window": 3,
        "stable_frames": 4,
        "max_missed_frames": 2,
        "association_radius_px": 10,
        "position_alpha": 0.65,
    }
    tracker = ClassificationTracker(classification, tracking)

    def candidate(x):
        return Candidate(1, [x, 10, x + 2, 12], [x + 1, 11], [1, 0], 2, 100,
                         3, True, 0)

    first = tracker.update(candidate(10), [10, 10, 12, 12])
    assert not first["track_confirmed"]
    second = tracker.update(candidate(11), [11, 10, 13, 12])
    assert second["classification_stable"]
    assert second["track_confirmed"]
    third = tracker.update(candidate(12), None)
    fourth = tracker.update(candidate(13), None)
    assert third["track_active"] and fourth["track_active"]
    assert third["track_confirmed"] and fourth["track_confirmed"]
    assert fourth["track_stable"]


def test_motion_blur_scales_with_exposure_and_direction():
    import numpy as np

    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[38:42, 58:62] = 255
    short, short_meta = apply_motion_blur(
        image, speed_mps=300, direction_camera=[0, 1, 0], exposure_s=1 / 2000,
        focal_length_px=1000, range_m=1000, samples=5,
    )
    long, long_meta = apply_motion_blur(
        image, speed_mps=300, direction_camera=[0, 1, 0], exposure_s=1 / 250,
        focal_length_px=1000, range_m=1000, samples=5,
    )
    assert short.shape == long.shape == image.shape
    assert long_meta["estimated_blur_extent_px"] > short_meta["estimated_blur_extent_px"]
    assert long_meta["translation_during_exposure_m"] == 1.2


def test_all_rgb_stage_mp4_writers(tmp_path):
    import numpy as np

    frame = np.zeros((256, 320, 3), dtype=np.uint8)
    candidate = Candidate(
        1, [150, 120, 152, 122], [151, 121], [1, 0], 2, 100, 3, True, 0
    )
    selected = {
        "xyxy": [149, 119, 153, 123],
        "confidence": 0.82,
        "class_id": 2,
        "class_name": "shahed",
    }
    track = {
        "classification_stable": True,
        "track_confirmed": True,
        "track_stable": True,
        "track_bbox_xyxy": [149, 119, 153, 123],
    }
    milestone = {
        "distance_m": 900.0,
        "frame_id": 12,
        "classification_label": "shahed",
    }
    blur = {"exposure_denominator": 1000.0, "estimated_blur_extent_px": 0.5}
    videos = []
    paths = []
    try:
        for sensor_name in ("tele_rgb",):
            for stage in STAGE_VIDEO_TITLES:
                path = tmp_path / f"{sensor_name}_{stage}.mp4"
                video = Video(path, 30.0, (320, 256))
                videos.append(video)
                paths.append(path)
                video.write(
                    _draw_stage_video(
                        frame, stage, candidate, selected, selected, track,
                        milestone, sensor_name, 600.0, 900.0, blur,
                    )
                )
            path = tmp_path / f"{sensor_name}_all_stages.mp4"
            video = Video(path, 30.0, (320, 256))
            videos.append(video)
            paths.append(path)
            video.write(frame)
    finally:
        for video in videos:
            video.close()
    assert len(paths) == 7
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)


def test_constant_velocity_kalman_converges_on_radar_track():
    kalman = ConstantVelocityKalman2D(acceleration_std_mps2=2.0)
    kalman.initialize([-1000.0, 3000.0], [80.0, 0.0], 20.0, 20.0)
    for step in range(1, 41):
        kalman.predict(0.1)
        true_x = -1000.0 + 8.333333333 * step
        kalman.update([true_x + (2.0 if step % 2 else -2.0), 3000.0], 15.0)
    state = kalman.snapshot()
    assert state["initialized"]
    assert abs(state["x_m"] - (-1000.0 + 8.333333333 * 40)) < 10.0
    assert abs(state["vx_mps"] - 83.33333333) < 5.0
    assert abs(state["y_m"] - 3000.0) < 2.0


def test_intercept_world_and_constraints(tmp_path):
    config = load_intercept_config(ROOT / "configs/intercept.yaml")
    metadata = build_intercept_world(tmp_path / "intercept.sdf", config)
    root = ET.parse(tmp_path / "intercept.sdf")
    target = root.find(".//model[@name='moving_shahed']")
    observer = root.find(".//model[@name='observer_camera']")
    assert target is not None and observer is not None
    assert target.findtext("static") == "false"
    assert target.find("link/collision[@name='shahed_collision']") is not None
    assert observer.find("link/collision[@name='pursuer_collision']") is not None
    contact_sensor = observer.find("link/sensor[@name='physical_contact']")
    assert contact_sensor is not None
    assert contact_sensor.get("type") == "contact"
    assert contact_sensor.findtext("contact/collision") == "pursuer_collision"
    assert contact_sensor.findtext("contact/topic") == metadata["physical_contact_topic"]
    plugins = {plugin.get("name") for plugin in root.findall(".//world/plugin")}
    assert "gz::sim::systems::Contact" in plugins
    position = [float(value) for value in target.findtext("pose").split()[:3]]
    assert math.isclose(math.hypot(position[0], position[1]), 7500.0, abs_tol=0.01)
    assert position[1] == 3000.0
    assert metadata["target_model_name"] == "moving_shahed"
    assert config["intercept"]["radar_radius_m"] == 7000.0
    assert config["intercept"]["target_speed_kmh"] == 300.0
    assert config["intercept"]["pursuer_max_speed_kmh"] == 400.0
    assert config["intercept"]["collision_distance_m"] == 3.0
    assert config["physical_contact"]["enabled"] is True
    assert config["physical_contact"]["continuous_detection"] is True
    assert config["physical_contact"]["target_box_size_m"] == [2.0, 0.5, 3.0]
    assert config["physical_contact"]["pursuer_radius_m"] == 0.5
    assert config["intercept"]["miss_abort_arm_distance_m"] == 1500.0
    assert config["intercept"]["miss_abort_growth_m"] == 50.0
    assert config["intercept"]["miss_abort_consecutive_frames"] == 15
    assert config["intercept"]["launch_trigger"] == "radar_entry"
    assert config["target_flight_path"]["max_bank_deg"] == 35.0
    assert config["camera"]["horizontal_fov_deg"] == 15.0
    assert config["camera"]["fps"] == 30.0
    assert config["camera"]["width"] == 1920
    assert config["camera"]["height"] == 1200
    assert config["camera"]["shutter_type"] == "global"
    assert config["camera"]["pixel_pitch_um"] == 3.0
    assert config["camera"]["lens_focal_length_mm"] == 21.88
    assert config["intercept"]["control_rate_hz"] == 30.0
    assert config["output"]["video_fps"] == 30.0
    assert config["detector"]["inference_size"] == 960
    assert config["detector"]["roi_size_px"] == 960
    assert config["detector"]["acquisition_inference_size"] == 960
    assert config["detector"]["tracking_inference_size"] == 640
    assert config["acquisition"]["processing_interval_frames"] == 1
    assert config["classification"]["handoff_mode"] == "candidate"
    assert config["classification"]["candidate_handoff_min_area_px"] == 10
    assert config["classification"]["candidate_handoff_requires_confirmation"] is True
    assert config["classification"]["candidate_handoff_stable_frames"] == 5
    assert config["tracking"]["candidate_bearing_only_guidance"] is True
    assert config["deployment_target"]["platform"] == "nvidia_jetson_orin_nano_super_8gb"
    assert config["deployment_target"]["performance_emulated"] is False
    assert "camera_lost_fallback_frames" not in config["intercept"]
    assert config["tracking"]["visual_kalman_measurement_noise_std_px"] == 4.0
    assert config["tracking"]["maneuver_prediction_horizon_s"] == 2.0
    assert config["tracking"]["maximum_navigation_turn_rate_deg_s"] == 12.0
    assert config["tracking"]["radar_intercept_smoothing_time_constant_s"] == 0.8
    assert config["tracking"]["radar_gimbal_smoothing_time_constant_s"] == 0.35
    assert config["tracking"]["radar_gimbal_max_rate_deg_s"] == 120.0
    assert config["target_maneuver"]["speed_variation_kmh"] == 25.0
    assert config["target_maneuver"]["lateral_amplitude_m"] == 15.0
    assert config["target_maneuver"]["altitude_amplitude_m"] == 10.0
    assert config["target_maneuver"]["transition_duration_s"] == 3.0


def test_continuous_collider_contact_prevents_tunnelling():
    contact = swept_sphere_box_contact(
        [-5.0, 0.0, 0.0], [5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [2.0, 0.5, 3.0], 0.5, [0.0, 0.0, 0.0],
    )
    assert contact["contact"] is True
    assert math.isclose(contact["fraction"], 0.35, abs_tol=1e-12)


def test_continuous_collider_contact_rejects_clear_miss():
    contact = swept_sphere_box_contact(
        [-5.0, 2.0, 0.0], [5.0, 2.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [2.0, 0.5, 3.0], 0.5, [0.0, 0.0, 0.0],
    )
    assert contact == {"contact": False, "fraction": None}


def test_miss_abort_requires_close_approach_growth_and_consecutive_frames():
    monitor = MissAbortMonitor(arm_distance_m=500.0, growth_m=25.0,
                               consecutive_frames=3)
    for distance in (900.0, 700.0, 510.0):
        assert not monitor.update(distance)
        assert not monitor.armed
    for distance in (490.0, 300.0, 100.0, 110.0, 124.0):
        assert not monitor.update(distance)
    assert monitor.armed
    assert not monitor.update(126.0)
    assert not monitor.update(130.0)
    assert monitor.update(140.0)
    assert monitor.snapshot()["opening_frames"] == 3


def test_miss_abort_streak_resets_when_range_closes_again():
    monitor = MissAbortMonitor(arm_distance_m=500.0, growth_m=25.0,
                               consecutive_frames=3)
    for distance in (400.0, 100.0, 126.0, 130.0):
        assert not monitor.update(distance)
    assert monitor.snapshot()["opening_frames"] == 2
    assert not monitor.update(129.0)
    assert monitor.snapshot()["opening_frames"] == 0


def test_camera_handoff_requires_current_stable_classification():
    assert not camera_handoff_ready("radar", {
        "classification_hit": False, "classification_stable": False,
    })
    assert not camera_handoff_ready("radar", {
        "classification_hit": True, "classification_stable": False,
    })
    assert camera_handoff_ready("radar", {
        "classification_hit": True, "classification_stable": True,
    })
    assert not camera_handoff_ready("camera", {
        "classification_hit": True, "classification_stable": True,
    })


def test_camera_handoff_comparison_modes():
    class Candidate:
        blob_area_px = 10
        confirmed = True

    candidate = Candidate()
    empty = {"classification_hit": False, "classification_stable": False}
    first = {"classification_hit": True, "classification_stable": False}
    assert camera_handoff_ready("radar", empty, candidate, "candidate")
    assert not camera_handoff_ready("radar", empty, None, "candidate")
    assert camera_handoff_ready("radar", first, None, "first_yolo")
    assert not camera_handoff_ready("radar", empty, candidate, "first_yolo")
    assert not camera_handoff_ready("camera", first, candidate, "candidate")
    assert camera_handoff_ready(
        "radar", empty, candidate, "candidate", 10, True, 5, 5
    )
    assert not camera_handoff_ready(
        "radar", empty, candidate, "candidate", 11, True, 5, 5
    )
    assert not camera_handoff_ready(
        "radar", empty, candidate, "candidate", 10, True, 4, 5
    )
    candidate.confirmed = False
    assert not camera_handoff_ready(
        "radar", empty, candidate, "candidate", 1, True, 5, 5
    )
    assert camera_handoff_ready(
        "radar", empty, candidate, "candidate", 1, False, 5, 5
    )


def test_optical_yaw_correction_uses_gazebo_camera_axis():
    assert optical_yaw_correction(1920.0, 3840, 14500.0) == 0.0
    assert optical_yaw_correction(2200.0, 3840, 14500.0) < 0.0
    assert optical_yaw_correction(1600.0, 3840, 14500.0) > 0.0
    assert optical_pitch_correction(1080.0, 2160, 14500.0) == 0.0
    assert optical_pitch_correction(1200.0, 2160, 14500.0) > 0.0
    assert optical_pitch_correction(900.0, 2160, 14500.0) < 0.0


def test_radar_pointing_is_low_passed_and_rate_limited():
    current = 0.0
    desired = math.radians(150.0)
    result = smooth_angle_step(
        current, desired, dt_s=1.0 / 30.0, time_constant_s=0.35,
        maximum_rate_rad_s=math.radians(120.0),
    )
    assert 0.0 < result <= math.radians(4.0) + 1e-12
    wrapped = smooth_angle_step(
        math.radians(179.0), math.radians(-179.0), dt_s=0.1,
        time_constant_s=0.35, maximum_rate_rad_s=math.radians(120.0),
    )
    assert wrapped > math.radians(179.0)


def test_radar_crossing_point_smoothing_rejects_one_step_jump():
    initial = smooth_point(None, [1000.0, 3000.0, 100.0], 0.1, 0.8)
    updated = smooth_point(initial, [1100.0, 2900.0, 120.0], 0.1, 0.8)
    assert initial == [1000.0, 3000.0, 100.0]
    assert 1000.0 < updated[0] < 1100.0
    assert 2900.0 < updated[1] < 3000.0
    assert 100.0 < updated[2] < 120.0


def test_kalman_position_translation_preserves_velocity():
    kalman = ConstantVelocityKalman2D(10.0)
    kalman.initialize([2200.0, 1080.0], [30.0, -2.0], 4.0, 20.0)
    kalman.translate_position([-280.0, 0.0])
    state = kalman.snapshot()
    assert state["x_m"] == 1920.0
    assert state["y_m"] == 1080.0
    assert state["vx_mps"] == 30.0
    assert state["vy_mps"] == -2.0
    kalman.limit_velocity(10.0)
    state = kalman.snapshot()
    assert state["vx_mps"] == 10.0
    assert state["vy_mps"] == -2.0


def test_predicted_crossing_is_a_straight_line_intercept():
    time_s, point = predict_intercept_point(
        [0.0, 0.0], [-6324.0, 3000.0], [83.333333333, 0.0], 111.111111111,
    )
    assert math.isclose(time_s, 38.7772, abs_tol=0.01)
    assert math.isclose(
        math.dist([0.0, 0.0], point), 111.111111111 * time_s, rel_tol=1e-9
    )
    assert math.isclose(point[1], 3000.0)


def test_bounded_3d_intercept_limits_maneuver_extrapolation():
    eta, point = predict_bounded_intercept_point(
        [0.0, 0.0, 100.0], [-6324.0, 3000.0, 100.0],
        [83.333333333, 12.0, 17.0], 111.111111111, 2.0,
    )
    assert eta > 30.0
    assert math.isclose(point[1], 3024.0, abs_tol=1e-9)
    assert math.isclose(point[2], 134.0, abs_tol=1e-9)


def test_camera_detection_world_ray_includes_gimbal_pose():
    ray = camera_detection_world_ray(
        1920.0, 1080.0, 3840, 2160, 14500.0,
        math.radians(90.0), math.radians(-10.0),
    )
    assert math.isclose(ray[0], 0.0, abs_tol=1e-9)
    assert ray[1] > 0.98
    assert math.isclose(ray[2], math.sin(math.radians(10.0)), abs_tol=1e-9)


def test_constant_velocity_kalman_3d_tracks_altitude():
    kalman = ConstantVelocityKalman3D(4.0)
    kalman.initialize([0.0, 0.0, 100.0], [80.0, 0.0, 5.0], 5.0, 10.0)
    for step in range(1, 21):
        kalman.predict(0.1)
        kalman.update([8.0 * step, 2.0, 100.0 + 0.5 * step], 3.0)
    state = kalman.snapshot()
    assert abs(state["x_m"] - 160.0) < 3.0
    assert abs(state["z_m"] - 110.0) < 2.0
    assert abs(state["vz_mps"] - 5.0) < 3.0


def test_maneuvering_target_respects_requested_envelopes():
    config = load_intercept_config(ROOT / "configs/intercept.yaml")
    maneuver = config["target_maneuver"]
    speeds, lateral, altitudes, lateral_velocities, vertical_velocities = [], [], [], [], []
    for index in range(1601):
        position, velocity, speed = maneuvering_target_state(
            -6800.0, 3000.0, 100.0, 300.0 / 3.6, index * 0.05, maneuver,
        )
        speeds.append(speed * 3.6)
        lateral.append(position[1] - 3000.0)
        altitudes.append(position[2] - 100.0)
        lateral_velocities.append(velocity[1])
        vertical_velocities.append(velocity[2])
    assert 275.0 <= min(speeds) <= max(speeds) <= 325.0
    assert max(abs(value) for value in lateral) <= 15.0
    assert max(abs(value) for value in altitudes) <= 10.0
    assert max(speeds) - min(speeds) > 1.0
    assert max(lateral) - min(lateral) > 1.0
    assert max(altitudes) - min(altitudes) > 1.0
    # Most samples are steady; only short transitions contain lateral/vertical motion.
    assert sum(abs(value) < 1e-12 for value in lateral_velocities) / len(lateral_velocities) > 0.8
    assert sum(abs(value) < 1e-12 for value in vertical_velocities) / len(vertical_velocities) > 0.8
    initial_position, initial_velocity, initial_speed = maneuvering_target_state(
        -6800.0, 3000.0, 100.0, 300.0 / 3.6, 10.0, maneuver,
    )
    assert math.isclose(initial_speed * 3.6, 300.0)
    assert initial_position[1:] == [3000.0, 100.0]
    assert initial_velocity[1:] == [0.0, 0.0]
