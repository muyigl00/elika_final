"""Image-only early acquisition, motion blur and lightweight tracking stages.

None of the classes in this module accept simulator pose or ground-truth
labels.  Ground truth is deliberately joined to their outputs by benchmark.py
only after a frame has been processed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass
class Candidate:
    candidate_id: int
    bbox_xyxy: list[float]
    center_xy: list[float]
    velocity_xy_px_frame: list[float]
    blob_area_px: int
    score: float
    hits_in_window: int
    confirmed: bool
    missed_frames: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OpticalFlowPointTracker:
    """Forward/backward-validated 30 FPS image-point tracker.

    The tracker consumes only camera pixels.  It deliberately does not infer
    range from a motion-blob box, because that box is not an object contour.
    """

    def __init__(
        self, win_size_px: int = 31, max_level: int = 3,
        max_error: float = 50.0, max_forward_backward_error_px: float = 3.0,
        max_missed_frames: int = 3,
    ) -> None:
        self.win_size_px = int(win_size_px)
        self.max_level = int(max_level)
        self.max_error = float(max_error)
        self.max_forward_backward_error_px = float(max_forward_backward_error_px)
        self.max_missed_frames = int(max_missed_frames)
        if self.win_size_px < 5 or self.win_size_px % 2 == 0:
            raise ValueError("optical-flow window must be odd and at least 5 pixels")
        if self.max_level < 0 or self.max_missed_frames < 0:
            raise ValueError("optical-flow levels and missed frames must be non-negative")
        if self.max_error <= 0.0 or self.max_forward_backward_error_px <= 0.0:
            raise ValueError("optical-flow error limits must be positive")
        self._previous_gray = None
        self._point = None
        self.missed_frames = 0
        self.updates = 0
        self.last_error = None
        self.last_forward_backward_error = None

    @property
    def initialized(self) -> bool:
        return self._previous_gray is not None and self._point is not None

    def initialize(self, frame, center_xy: list[float] | tuple[float, float]) -> None:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        point = np.asarray(center_xy, dtype=np.float32).reshape(1, 1, 2)
        height, width = gray.shape
        x, y = map(float, point.reshape(2))
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise ValueError("optical-flow seed must be inside the image")
        self._previous_gray = gray
        self._point = point
        self.missed_frames = 0
        self.last_error = None
        self.last_forward_backward_error = None

    def update(self, frame) -> dict[str, Any] | None:
        import cv2
        import numpy as np

        if not self.initialized:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        parameters = {
            "winSize": (self.win_size_px, self.win_size_px),
            "maxLevel": self.max_level,
            "criteria": (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01
            ),
        }
        next_point, status, error = cv2.calcOpticalFlowPyrLK(
            self._previous_gray, gray, self._point, None, **parameters
        )
        valid = bool(status is not None and status.reshape(-1)[0])
        fb_error = math.inf
        scalar_error = math.inf
        if valid:
            back_point, back_status, _back_error = cv2.calcOpticalFlowPyrLK(
                gray, self._previous_gray, next_point, None, **parameters
            )
            valid = bool(back_status is not None and back_status.reshape(-1)[0])
            if valid:
                fb_error = float(np.linalg.norm(back_point - self._point))
                scalar_error = float(error.reshape(-1)[0])
                x, y = map(float, next_point.reshape(2))
                height, width = gray.shape
                valid = (
                    math.isfinite(fb_error)
                    and math.isfinite(scalar_error)
                    and fb_error <= self.max_forward_backward_error_px
                    and scalar_error <= self.max_error
                    and 0.0 <= x < width
                    and 0.0 <= y < height
                )
        self._previous_gray = gray
        self.last_error = scalar_error
        self.last_forward_backward_error = fb_error
        if not valid:
            self.missed_frames += 1
            if self.missed_frames > self.max_missed_frames:
                self._point = None
            return None
        self._point = next_point
        self.missed_frames = 0
        self.updates += 1
        return {
            "center_xy": [float(value) for value in next_point.reshape(2)],
            "error": scalar_error,
            "forward_backward_error_px": fb_error,
        }


class ConstantVelocityKalman2D:
    """Linear x/y position and velocity filter for radar track measurements."""

    def __init__(self, acceleration_std_mps2: float = 8.0) -> None:
        import numpy as np

        self._np = np
        self.acceleration_variance = float(acceleration_std_mps2) ** 2
        if not math.isfinite(self.acceleration_variance) or self.acceleration_variance <= 0:
            raise ValueError("acceleration_std_mps2 must be finite and positive")
        self.state = np.zeros(4, dtype=np.float64)
        self.covariance = np.eye(4, dtype=np.float64)
        self.initialized = False

    def initialize(
        self,
        position_xy_m: tuple[float, float] | list[float],
        velocity_xy_mps: tuple[float, float] | list[float] = (0.0, 0.0),
        position_std_m: float = 30.0,
        velocity_std_mps: float = 40.0,
    ) -> None:
        np = self._np
        values = [*position_xy_m, *velocity_xy_mps]
        if len(values) != 4 or not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Kalman initial state must contain four finite values")
        self.state = np.array(values, dtype=np.float64)
        self.covariance = np.diag(
            [float(position_std_m) ** 2] * 2 + [float(velocity_std_mps) ** 2] * 2
        )
        self.initialized = True

    def predict(self, dt_s: float) -> list[float]:
        if not self.initialized:
            raise RuntimeError("Kalman filter is not initialized")
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Kalman dt must be finite and positive")
        np = self._np
        transition = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        noise_axis = np.array(
            [[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]],
            dtype=np.float64,
        ) * self.acceleration_variance
        process_noise = np.zeros((4, 4), dtype=np.float64)
        process_noise[np.ix_([0, 2], [0, 2])] = noise_axis
        process_noise[np.ix_([1, 3], [1, 3])] = noise_axis
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process_noise
        return self.state.tolist()

    def update(self, position_xy_m: tuple[float, float] | list[float], noise_std_m: float) -> list[float]:
        if not self.initialized:
            raise RuntimeError("Kalman filter is not initialized")
        np = self._np
        measurement = np.asarray(position_xy_m, dtype=np.float64)
        if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
            raise ValueError("Radar measurement must contain two finite values")
        noise = float(noise_std_m)
        if not math.isfinite(noise) or noise <= 0:
            raise ValueError("Radar noise must be finite and positive")
        observation = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        innovation = measurement - observation @ self.state
        innovation_covariance = (
            observation @ self.covariance @ observation.T + np.eye(2) * noise ** 2
        )
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        identity = np.eye(4)
        # Joseph form retains a symmetric positive covariance under rounding.
        correction = identity - gain @ observation
        measurement_covariance = np.eye(2) * noise ** 2
        self.covariance = (
            correction @ self.covariance @ correction.T
            + gain @ measurement_covariance @ gain.T
        )
        return self.state.tolist()

    def translate_position(self, delta_xy: tuple[float, float] | list[float]) -> list[float]:
        """Apply a known coordinate-frame translation without a measurement.

        This is used by the image-plane filter after a commanded camera turn:
        the camera rotation recenters the predicted pixel location while its
        estimated image velocity and covariance remain unchanged.
        """
        if not self.initialized:
            raise RuntimeError("Kalman filter is not initialized")
        delta = self._np.asarray(delta_xy, dtype=self._np.float64)
        if delta.shape != (2,) or not self._np.all(self._np.isfinite(delta)):
            raise ValueError("position translation must contain two finite values")
        self.state[:2] += delta
        return self.state.tolist()

    def limit_velocity(self, maximum_abs: float) -> list[float]:
        """Clamp both velocity components to reject runaway predictions."""
        if not self.initialized:
            raise RuntimeError("Kalman filter is not initialized")
        limit = float(maximum_abs)
        if not math.isfinite(limit) or limit <= 0.0:
            raise ValueError("velocity limit must be finite and positive")
        self.state[2:] = self._np.clip(self.state[2:], -limit, limit)
        return self.state.tolist()

    def snapshot(self) -> dict[str, Any]:
        return {
            "initialized": self.initialized,
            "x_m": None if not self.initialized else float(self.state[0]),
            "y_m": None if not self.initialized else float(self.state[1]),
            "vx_mps": None if not self.initialized else float(self.state[2]),
            "vy_mps": None if not self.initialized else float(self.state[3]),
            "position_std_m": None if not self.initialized else [
                math.sqrt(max(0.0, float(self.covariance[0, 0]))),
                math.sqrt(max(0.0, float(self.covariance[1, 1]))),
            ],
        }


class ConstantVelocityKalman3D:
    """Constant-velocity x/y/z filter used for radar and visual world tracks."""

    def __init__(self, acceleration_std_mps2: float = 8.0) -> None:
        import numpy as np

        self._np = np
        self.acceleration_variance = float(acceleration_std_mps2) ** 2
        if not math.isfinite(self.acceleration_variance) or self.acceleration_variance <= 0:
            raise ValueError("acceleration_std_mps2 must be finite and positive")
        self.state = np.zeros(6, dtype=np.float64)
        self.covariance = np.eye(6, dtype=np.float64)
        self.initialized = False

    def initialize(
        self,
        position_xyz_m: tuple[float, float, float] | list[float],
        velocity_xyz_mps: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        position_std_m: float = 30.0,
        velocity_std_mps: float = 40.0,
    ) -> None:
        values = [*position_xyz_m, *velocity_xyz_mps]
        if len(values) != 6 or not all(math.isfinite(float(value)) for value in values):
            raise ValueError("3D Kalman initial state must contain six finite values")
        self.state = self._np.array(values, dtype=self._np.float64)
        self.covariance = self._np.diag(
            [float(position_std_m) ** 2] * 3 + [float(velocity_std_mps) ** 2] * 3
        )
        self.initialized = True

    def predict(self, dt_s: float) -> list[float]:
        if not self.initialized:
            raise RuntimeError("3D Kalman filter is not initialized")
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Kalman dt must be finite and positive")
        np = self._np
        transition = np.eye(6, dtype=np.float64)
        transition[0, 3] = transition[1, 4] = transition[2, 5] = dt
        process_noise = np.zeros((6, 6), dtype=np.float64)
        noise_axis = np.array(
            [[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]],
            dtype=np.float64,
        ) * self.acceleration_variance
        for position_index, velocity_index in ((0, 3), (1, 4), (2, 5)):
            process_noise[np.ix_([position_index, velocity_index],
                                 [position_index, velocity_index])] = noise_axis
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process_noise
        return self.state.tolist()

    def update(self, position_xyz_m: tuple[float, float, float] | list[float],
               noise_std_m: float) -> list[float]:
        if not self.initialized:
            raise RuntimeError("3D Kalman filter is not initialized")
        np = self._np
        measurement = np.asarray(position_xyz_m, dtype=np.float64)
        if measurement.shape != (3,) or not np.all(np.isfinite(measurement)):
            raise ValueError("3D measurement must contain three finite values")
        noise = float(noise_std_m)
        if not math.isfinite(noise) or noise <= 0.0:
            raise ValueError("measurement noise must be finite and positive")
        observation = np.zeros((3, 6), dtype=np.float64)
        observation[0, 0] = observation[1, 1] = observation[2, 2] = 1.0
        innovation = measurement - observation @ self.state
        measurement_covariance = np.eye(3) * noise ** 2
        innovation_covariance = (
            observation @ self.covariance @ observation.T + measurement_covariance
        )
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        identity = np.eye(6)
        correction = identity - gain @ observation
        self.covariance = (
            correction @ self.covariance @ correction.T
            + gain @ measurement_covariance @ gain.T
        )
        return self.state.tolist()

    def snapshot(self) -> dict[str, Any]:
        names = ("x", "y", "z", "vx", "vy", "vz")
        result: dict[str, Any] = {"initialized": self.initialized}
        for index, name in enumerate(names):
            result[f"{name}_m" if index < 3 else f"{name}_mps"] = (
                None if not self.initialized else float(self.state[index])
            )
        result["position_std_m"] = None if not self.initialized else [
            math.sqrt(max(0.0, float(self.covariance[index, index])))
            for index in range(3)
        ]
        return result


def _normalized(direction: list[float] | tuple[float, ...]) -> tuple[float, float, float]:
    if len(direction) != 3:
        raise ValueError("motion direction must contain forward, right and down components")
    values = tuple(float(value) for value in direction)
    length = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("motion direction must be finite and non-zero")
    return tuple(value / length for value in values)


def apply_motion_blur(
    frame,
    *,
    speed_mps: float,
    direction_camera: list[float] | tuple[float, ...],
    exposure_s: float,
    focal_length_px: float,
    range_m: float,
    samples: int,
):
    """Integrate a translational pinhole-camera exposure.

    ``direction_camera`` is ``[forward, right, down]``. Forward motion causes
    radial expansion; right/down motion causes image-plane translation. The
    range is used only by this synthetic sensor model, never by acquisition or
    tracking. The returned metadata records the applied image displacement.
    """
    import cv2
    import numpy as np

    speed_mps = float(speed_mps)
    exposure_s = float(exposure_s)
    focal_length_px = float(focal_length_px)
    range_m = max(0.1, float(range_m))
    samples = max(1, int(samples))
    direction = _normalized(direction_camera)
    displacement_m = speed_mps * exposure_s
    forward_m = displacement_m * direction[0]
    right_m = displacement_m * direction[1]
    down_m = displacement_m * direction[2]
    height, width = frame.shape[:2]
    cx, cy = width / 2.0, height / 2.0
    lateral_x_px = -focal_length_px * right_m / range_m
    lateral_y_px = -focal_length_px * down_m / range_m
    radial_corner_px = (
        abs(forward_m) / max(0.1, range_m - abs(forward_m) / 2.0)
        * math.hypot(cx, cy)
    )
    blur_extent_px = math.hypot(lateral_x_px, lateral_y_px) + radial_corner_px
    metadata = {
        "exposure_s": exposure_s,
        "exposure_denominator": 1.0 / exposure_s,
        "speed_mps": speed_mps,
        "direction_camera": list(direction),
        "translation_during_exposure_m": displacement_m,
        "lateral_blur_x_px": lateral_x_px,
        "lateral_blur_y_px": lateral_y_px,
        "radial_blur_at_corner_px": radial_corner_px,
        "estimated_blur_extent_px": blur_extent_px,
        "samples": samples,
    }
    if samples == 1 or exposure_s <= 0.0 or blur_extent_px < 0.03:
        return frame.copy(), metadata

    # Use uint16 accumulation: configured sample counts stay far below the
    # overflow boundary and avoid a 4K float32 accumulation buffer.
    accumulator = np.zeros_like(frame, dtype=np.uint16)
    fractions = np.linspace(-0.5, 0.5, samples)
    for fraction in fractions:
        distance = max(0.1, range_m - forward_m * fraction)
        scale = range_m / distance
        shift_x = lateral_x_px * fraction
        shift_y = lateral_y_px * fraction
        matrix = np.array(
            [
                [scale, 0.0, cx * (1.0 - scale) + shift_x],
                [0.0, scale, cy * (1.0 - scale) + shift_y],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        accumulator += warped.astype(np.uint16)
    return (accumulator // samples).astype(np.uint8), metadata


class EarlyAcquisition:
    """Confirm tiny temporally changing blobs without class information."""

    def __init__(self, config: dict[str, Any]) -> None:
        import cv2

        # Ultralytics disables OpenCV's internal worker pool at import time to
        # protect multi-process DataLoaders.  This project uses a single live
        # stream, so restore an explicit, bounded worker count for the 4K
        # acquisition operations.  OpenCV treats zero as parallelism disabled
        # and reports one effective thread.
        self.requested_opencv_threads = int(config.get("opencv_threads", 2))
        if self.requested_opencv_threads < 0:
            raise ValueError("acquisition.opencv_threads must be zero or positive")
        cv2.setNumThreads(self.requested_opencv_threads)
        self.effective_opencv_threads = int(cv2.getNumThreads())
        self.components_algorithm = str(
            config.get("connected_components_algorithm", "default")
        ).lower()
        if self.components_algorithm not in {"default", "grana"}:
            raise ValueError(
                "acquisition.connected_components_algorithm must be default or grana"
            )
        self.roi_size_px = int(config.get("roi_size_px", 0))
        if self.roi_size_px < 0:
            raise ValueError("acquisition.roi_size_px must be zero or positive")
        self.processing_interval_frames = int(config.get("processing_interval_frames", 1))
        if self.processing_interval_frames < 1:
            raise ValueError("acquisition.processing_interval_frames must be positive")
        self.background_update_interval = int(config.get("background_update_interval", 1))
        if self.background_update_interval < 1:
            raise ValueError("acquisition.background_update_interval must be positive")
        self.threshold = int(config["difference_threshold"])
        self.min_area = int(config["min_blob_area_px"])
        self.max_area = int(config["max_blob_area_px"])
        self.max_dimension = int(config["max_blob_dimension_px"])
        self.association_radius = float(config["association_radius_px"])
        self.confirmation_hits = int(config["confirmation_hits"])
        self.window = int(config["confirmation_window"])
        self.max_missed = int(config["max_missed_frames"])
        self.background_alpha = float(config["background_alpha"])
        self._background = None
        self._previous = None
        self._candidate_id = 0
        self._active: dict[str, Any] | None = None
        self._processed_frames = 0

    def _blobs(self, gray) -> list[dict[str, Any]]:
        import cv2
        import numpy as np

        if self._previous is None:
            self._previous = gray.copy()
            self._background = gray.astype(np.float32)
            return []
        temporal = cv2.absdiff(gray, self._previous)
        background = cv2.absdiff(gray, cv2.convertScaleAbs(self._background))
        difference = cv2.max(temporal, background)
        _, mask = cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)
        if self.components_algorithm == "grana":
            count, _labels, stats, centroids = (
                cv2.connectedComponentsWithStatsWithAlgorithm(
                    mask, 8, cv2.CV_32S, cv2.CCL_GRANA
                )
            )
        else:
            count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        blobs: list[dict[str, Any]] = []
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index])
            if not self.min_area <= area <= self.max_area:
                continue
            if width > self.max_dimension or height > self.max_dimension:
                continue
            cx, cy = (float(value) for value in centroids[index])
            score = float(difference[y : y + height, x : x + width].sum())
            blobs.append(
                {
                    "bbox": [float(x), float(y), float(x + width), float(y + height)],
                    "center": [cx, cy],
                    "area": area,
                    "score": score,
                }
            )
        self._previous = gray.copy()
        self._processed_frames += 1
        if self._processed_frames % self.background_update_interval == 0:
            effective_alpha = 1.0 - (
                1.0 - self.background_alpha
            ) ** self.background_update_interval
            cv2.accumulateWeighted(gray, self._background, effective_alpha)
        return blobs

    def update(self, frame, frame_id: int) -> Candidate | None:
        import cv2

        if int(frame_id) % self.processing_interval_frames != 0:
            return None
        origin_x = origin_y = 0
        source = frame
        if self.roi_size_px:
            height, width = frame.shape[:2]
            roi_width = min(width, self.roi_size_px)
            roi_height = min(height, self.roi_size_px)
            origin_x = max(0, (width - roi_width) // 2)
            origin_y = max(0, (height - roi_height) // 2)
            source = frame[
                origin_y : origin_y + roi_height,
                origin_x : origin_x + roi_width,
            ]
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        blobs = self._blobs(gray)
        selected = None
        if self._active is not None and blobs:
            predicted = [
                self._active["center"][0] + self._active["velocity"][0],
                self._active["center"][1] + self._active["velocity"][1],
            ]
            ranked = sorted(
                blobs,
                key=lambda blob: math.dist(blob["center"], predicted),
            )
            if math.dist(ranked[0]["center"], predicted) <= self.association_radius:
                selected = ranked[0]
        elif blobs:
            selected = max(blobs, key=lambda blob: blob["score"])

        if selected is None:
            if self._active is None:
                return None
            self._active["history"].append((int(frame_id), False))
            self._active["missed"] += 1
            self._active["center"][0] += self._active["velocity"][0]
            self._active["center"][1] += self._active["velocity"][1]
            if self._active["missed"] > self.max_missed:
                self._active = None
                return None
        elif self._active is None:
            self._candidate_id += 1
            self._active = {
                "id": self._candidate_id,
                "center": selected["center"],
                "velocity": [0.0, 0.0],
                "bbox": selected["bbox"],
                "area": selected["area"],
                "score": selected["score"],
                "history": deque([(int(frame_id), True)], maxlen=self.window),
                "missed": 0,
            }
        else:
            old_center = self._active["center"]
            measured_velocity = [
                selected["center"][0] - old_center[0],
                selected["center"][1] - old_center[1],
            ]
            self._active["velocity"] = [
                0.55 * self._active["velocity"][axis] + 0.45 * measured_velocity[axis]
                for axis in range(2)
            ]
            self._active.update(
                center=selected["center"], bbox=selected["bbox"],
                area=selected["area"], score=selected["score"], missed=0,
            )
            self._active["history"].append((int(frame_id), True))

        hits = sum(hit for _frame, hit in self._active["history"])
        return Candidate(
            candidate_id=self._active["id"],
            bbox_xyxy=[
                self._active["bbox"][0] + origin_x,
                self._active["bbox"][1] + origin_y,
                self._active["bbox"][2] + origin_x,
                self._active["bbox"][3] + origin_y,
            ],
            center_xy=[
                self._active["center"][0] + origin_x,
                self._active["center"][1] + origin_y,
            ],
            velocity_xy_px_frame=list(self._active["velocity"]),
            blob_area_px=int(self._active["area"]),
            score=float(self._active["score"]),
            hits_in_window=int(hits),
            confirmed=hits >= self.confirmation_hits,
            missed_frames=int(self._active["missed"]),
        )


def crop_candidate_roi(frame, candidate: Candidate, size_px: int):
    """Return a bounded square ROI and its full-frame origin."""
    return crop_box_roi(frame, candidate.bbox_xyxy, size_px)


def crop_box_roi(frame, bbox_xyxy: list[float], size_px: int):
    """Return a bounded square ROI centered on an image-space box."""
    height, width = frame.shape[:2]
    size = min(int(size_px), width, height)
    cx = (float(bbox_xyxy[0]) + float(bbox_xyxy[2])) / 2.0
    cy = (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) / 2.0
    x1 = max(0, min(width - size, round(cx - size / 2)))
    y1 = max(0, min(height - size, round(cy - size / 2)))
    return frame[y1 : y1 + size, x1 : x1 + size], (x1, y1)


def translate_box(box: list[float], origin: tuple[int, int]) -> list[float]:
    return [
        box[0] + origin[0], box[1] + origin[1],
        box[2] + origin[0], box[3] + origin[1],
    ]


class ClassificationTracker:
    """Keep classification evidence and an alpha-beta image-plane track."""

    def __init__(self, classification: dict[str, Any], tracking: dict[str, Any]) -> None:
        self.class_window = int(classification["stability_window"])
        self.class_hits_required = int(classification["stable_hits"])
        self.class_history: deque[bool] = deque(maxlen=self.class_window)
        self.track_confirm_hits = int(tracking["confirmation_hits"])
        self.track_window = int(tracking["confirmation_window"])
        self.stable_frames_required = int(tracking["stable_frames"])
        self.max_missed = int(tracking["max_missed_frames"])
        self.association_radius = float(tracking["association_radius_px"])
        self.alpha = float(tracking["position_alpha"])
        self.track_history: deque[bool] = deque(maxlen=self.track_window)
        self.first_classified = False
        self.stable_classification = False
        self.track_confirmed = False
        self.track_stable = False
        self.center: list[float] | None = None
        self.velocity = [0.0, 0.0]
        self.size = [1.0, 1.0]
        self.age = 0
        self.missed = 0

    @staticmethod
    def _measurement(box: list[float]) -> tuple[list[float], list[float]]:
        return (
            [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
            [max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])],
        )

    def update(
        self,
        candidate: Candidate | None,
        classification_box: list[float] | None,
    ) -> dict[str, Any]:
        classification_hit = classification_box is not None
        self.class_history.append(classification_hit)
        if classification_hit:
            self.first_classified = True
        if self.first_classified and sum(self.class_history) >= self.class_hits_required:
            # Once a live track has accumulated stable class evidence, isolated
            # detector misses must not erase the identity.
            self.stable_classification = True

        measurement_box = classification_box
        source = "classification" if classification_box is not None else None
        if measurement_box is None and self.center is not None and candidate is not None:
            predicted = [self.center[0] + self.velocity[0], self.center[1] + self.velocity[1]]
            if math.dist(candidate.center_xy, predicted) <= self.association_radius:
                measurement_box = candidate.bbox_xyxy
                source = "acquisition"

        if self.center is None and classification_box is not None:
            self.center, self.size = self._measurement(classification_box)
            self.velocity = [0.0, 0.0]
            self.age = 1
            self.missed = 0
            self.track_history.append(True)
        elif self.center is not None:
            self.age += 1
            predicted = [self.center[0] + self.velocity[0], self.center[1] + self.velocity[1]]
            if measurement_box is None:
                self.center = predicted
                self.missed += 1
                self.track_history.append(False)
            else:
                measured_center, measured_size = self._measurement(measurement_box)
                residual = [measured_center[i] - predicted[i] for i in range(2)]
                self.center = [predicted[i] + self.alpha * residual[i] for i in range(2)]
                self.velocity = [self.velocity[i] + 0.35 * residual[i] for i in range(2)]
                self.size = [
                    self.alpha * measured_size[i] + (1.0 - self.alpha) * self.size[i]
                    for i in range(2)
                ]
                self.missed = 0
                self.track_history.append(True)
            if self.missed > self.max_missed:
                self.center = None
                self.velocity = [0.0, 0.0]
                self.track_history.clear()
                self.class_history.clear()
                self.first_classified = False
                self.stable_classification = False
                self.track_confirmed = False
                self.track_stable = False

        if self.center is not None:
            if (
                not self.track_confirmed
                and sum(self.track_history) >= self.track_confirm_hits
                and self.stable_classification
            ):
                self.track_confirmed = True
            if (
                not self.track_stable
                and self.track_confirmed
                and self.age >= self.stable_frames_required
            ):
                self.track_stable = True
            bbox = [
                self.center[0] - self.size[0] / 2.0,
                self.center[1] - self.size[1] / 2.0,
                self.center[0] + self.size[0] / 2.0,
                self.center[1] + self.size[1] / 2.0,
            ]
        else:
            bbox = None
        return {
            "classification_hit": classification_hit,
            "classification_hits_in_window": int(sum(self.class_history)),
            "classification_stable": self.stable_classification,
            "track_active": self.center is not None,
            "track_confirmed": self.track_confirmed,
            "track_stable": self.track_stable,
            "track_age_frames": self.age,
            "track_missed_frames": self.missed,
            "track_measurement_source": source,
            "track_bbox_xyxy": bbox,
            "track_center_xy": None if self.center is None else list(self.center),
            "track_velocity_xy_px_frame": list(self.velocity),
        }
