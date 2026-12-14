# Native Real/Simulation Shahed Observer

This directory is independent from `shahed_detection_benchmark_native`. It
retains the complete native Gazebo benchmark, but adds a passive real-sensor and
hardware-in-the-loop path. The real path deliberately publishes no actuator,
autopilot, offboard or collision commands; see `REAL_SYSTEM_SCOPE.md`.

## Real and HIL path

- C++ OpenCV-DNN ONNX detector (`shahed_onnx_detector`)
- typed, timestamped ROS 2 detection and tracking messages
- radar target odometry, own odometry, camera calibration and gimbal inputs
- C++ 3D constant-velocity Kalman filter
- radar initialization and subsequent YOLO/camera world-bearing updates
- passive closest-point-of-approach report
- freshness watchdogs and `/diagnostics`
- rosbag recording
- replay of an existing Gazebo run through the same ROS topics

Install and build without a container or root access:

```bash
bash scripts/setup.sh
bash scripts/build_real.sh
bash scripts/verify_real.sh
```

Start the passive observer with a camera driver already publishing
`/camera/image_raw` and `/camera/camera_info`:

```bash
REAL_INFERENCE_BACKEND=opencv_cpu bash scripts/run_real_observer.sh
```

On a system whose OpenCV DNN build has CUDA support, use
`REAL_INFERENCE_BACKEND=opencv_cuda`. On Jetson, the supplied ONNX remains the
neutral artifact and the existing TensorRT-FP16 preparation script builds the
device-specific engine.

Record all real inputs and outputs:

```bash
bash scripts/record_real.sh
```

For HIL/replay, start the observer and replay a copied simulation recording in
a second shell:

```bash
python scripts/real/replay_simulation.py /path/to/intercept_recording
```

This is a native migration of `shahed_detection_benchmark`. It preserves the
benchmark logic, configurations, YOLO checkpoint and Shahed mesh, but does not
copy its Apptainer image, mounted runtime, caches, logs or recordings.

## Architecture

- one project-local Pixi environment (no container, SIF, venv or root access)
- ROS 2 Jazzy and Gazebo Harmonic from RoboStack
- native Gazebo Ogre2 rendering
- CUDA 12.8 PyTorch / Ultralytics YOLO on the allocated NVIDIA GPU
- Python acquisition/classification/tracking pipeline
- small native C++ Gazebo transport helper
- one RGB tele camera; no thermal or pseudo-thermal stream

The default detector profile is intended as the portable Jetson baseline:
the RGB camera renders at 3840x2160, early acquisition selects a 640 px
crop at native source resolution, and the small YOLO26n-P2 model processes that
ROI at `imgsz=640`. This preserves distant pixels better than shrinking the
entire 4K frame to 640 and avoids upscaling a 640 px ROI to 1920.

## Jetson deployment artifacts

Export the neutral static-batch ONNX model on an allocated GPU:

```bash
sbatch scripts/export_model.slurm --imgsz 640
```

Copy `models/deployment/shahed_yolo26n_p2_640.onnx` and its JSON metadata to
the Jetson. Build the FP16 engine **on that Jetson**, using the TensorRT shipped
with its JetPack release:

```bash
bash scripts/prepare_jetson_fp16.sh
```

The generated `.engine`, timing cache and benchmark files are deliberately
ignored by Git. TensorRT engines are compiled artifacts for the build platform,
TensorRT version and GPU; an L40S engine must not be deployed to an Orin.

## Setup

```bash
cd elika
bash scripts/setup.sh
bash scripts/verify.sh
```

Apple-Silicon macOS uses a separate one-environment MPS/Metal path so the
working Linux/CUDA lock remains unchanged. See [MACOS.md](MACOS.md):

```bash
bash scripts/setup_macos.sh
bash scripts/run_macos_pipeline.sh --source /absolute/path/input.mp4 --quick
```

For transfer to another x86_64 Linux workstation, system/GPU requirements and
archive instructions are in [PORTABILITY.md](PORTABILITY.md). No root access,
container, system ROS or system CUDA toolkit is required; the host needs a
working NVIDIA driver.

`setup.sh` downloads a project-local Pixi executable if necessary, resolves the
checked-in `pixi.lock`, and builds the C++ Gazebo helper. It requires neither
`sudo` nor a system ROS installation. The environment currently contains
PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.148, ROS 2
Jazzy, Gazebo 8.10 and OpenCV 5.0.

The static verification starts no simulation. GPU verification must run inside
an allocation:

```bash
bash scripts/verify_gpu.sh
```

## Onboard pipeline performance (without simulation)

The replay benchmark starts no Gazebo or ROS graph. It feeds a recorded 4K
camera stream through early acquisition, FP16 YOLO, classification/tracking,
2-D/3-D Kalman filters, guidance math and telemetry while sampling CPU, RAM,
GPU, VRAM, power, clocks and temperature:

```bash
bash scripts/run_pipeline_performance.sh
```

It tests 320/640/960 at 30 YOLO updates/s and 1920 at both 10 and 30 updates/s,
in maximum-throughput and 30-FPS-paced modes. Outputs are written below
`results/pipeline_performance_<job-id>/`; `result.json` contains raw metrics,
`report.md` summarizes the run, and `hardware_sizing.md` derives the minimum
compute/memory targets. Rebuild the sizing report without another GPU run:

The former 50-60 ms full-4K moving-blob bottleneck has been removed by the
radar-cued ROI/rate/GRANA changes. The current benchmark measures candidate
acquisition separately, so a regression is immediately visible. Its sub-profile
and optimization options are documented in
[PERFORMANCE_PREPROCESSING_ANALYSIS.md](PERFORMANCE_PREPROCESSING_ANALYSIS.md).
The isolated `0,1,2,4,8` OpenCV worker comparison is documented in
[PREPROCESSING_THREAD_REPORT.md](PREPROCESSING_THREAD_REPORT.md); the measured
default for this build is two workers.
The implemented ROI/rate/GRANA comparison and complete before/after GPU replay
are summarized in
[PREPROCESSING_OPTIMIZATION_REPORT.md](PREPROCESSING_OPTIMIZATION_REPORT.md).

```bash
./tools/pixi run --locked python scripts/analyze_pipeline_performance.py \
  results/pipeline_performance_<job-id>/result.json
```

## Run locally or with SLURM

### CAM-3576Q38 resource-envelope projection

The following benchmark reserves eight CPU cores and 8 GB RAM, measures the
current 10-px candidate pipeline, and replaces CUDA inference analytically with
a 6-TOPS INT8 RKNN roofline. It reports optimistic, nominal and conservative
ARM/NPU assumptions for the current serial search path, a separate bounded
candidate-worker design, and post-handoff tracking. It is not a substitute for
an RKNN benchmark on the physical board.

```bash
bash scripts/run_cam3576_projection.sh
```

On a normal Linux workstation without SLURM:

```bash
bash run.sh --local configs/benchmark.yaml --smoke
```

On the configured cluster:

```bash
sbatch scripts/run_benchmark.slurm configs/benchmark.yaml --smoke
```

or through the validated wrapper:

```bash
bash run.sh configs/benchmark.yaml --smoke
```

SLURM resource directives can be overridden without editing the script, for
example:

```bash
sbatch --gres=gpu:l40s:1 --cpus-per-task=8 --mem=32G --time=01:00:00 \
  scripts/run_benchmark.slurm configs/benchmark.yaml --smoke
```

Full benchmark:

```bash
bash run.sh configs/benchmark.yaml
```

Long-range optical profile:

```bash
bash run.sh configs/long_range_tele.yaml --speeds-kmh 1200
```

## Radar-cued fly-by interception

The independent interception scenario starts the pursuer at the radar center,
lets a 300 km/h Shahed pass at a nominal 3 km offset, and launches the pursuer
at up to 400 km/h when the target enters the 7 km radar circle. A constant-
velocity Kalman filter initially drives pursuit and camera pointing. The
lightweight candidate detector runs on every 30 FPS camera frame. Guidance
hands over permanently from radar to camera after a moving region of at least
10 px2 has remained valid for five consecutive frames. This threshold is the
validated default; it can still be overridden from the CLI.
The optical profile uses a 15 degree horizontal FOV and 1920x1200 global-shutter
camera frames. Candidate acquisition uses a native-pixel 960 px ROI. YOLO uses
a 960 px acquisition ROI and a 640 px tracking ROI.
The camera is consumed directly through Gazebo Transport, avoiding an additional
raw 4K ROS image bridge while the remaining simulation stays ROS 2 compatible.
The pursuer commands camera-bearing guidance and ends on physical collider
contact. The first confirmed candidate handoff is latched for the rest of the
run: later YOLO or optical-flow misses never switch guidance back to radar.
Radar initially solves and latches a future trajectory crossing point;
the pursuer flies a straight heading toward that point instead of curving after
the target's current position. From the optical handoff onward a separate
image-plane filter receives candidate, forward/backward-validated optical-flow
and later YOLO centers. Candidate mode never converts blob size into target
range: camera pose plus image coordinates provide line-of-sight bearing and its
filtered rate drives proportional navigation. Radar measurements and the radar
Kalman position no longer affect flight direction after handoff. Radar is not
used as a hidden fallback.
Before handoff, the radar-predicted crossing point and virtual gimbal line of
sight are first-order filtered. The gimbal is also rate-limited, so individual
noisy radar updates do not create visible pointing or course steps. Tune this
with `radar_intercept_smoothing_time_constant_s`,
`radar_gimbal_smoothing_time_constant_s` and
`radar_gimbal_max_rate_deg_s` in `configs/intercept.yaml`.
Camera rendering, control and recorded video run at 1920x1200/30 FPS; the radius exit
remains a no-collision termination. A second miss guard arms after the pursuer
comes within 1500 m. It aborts with `missed_after_closest_approach` when the true
3D separation has grown at least 50 m beyond the achieved minimum for 15
consecutive, opening-range frames. A closing frame resets this streak.

The default interception target makes occasional independent course changes
instead of oscillating continuously. Speed varies by at most +/-25 km/h,
lateral offset by +/-15 m and altitude by +/-10 m. Each channel holds a stable
value for a long interval and uses a three-second cosine-smoothed transition to
the next deterministic random value. These maneuvers are configured in
`target_maneuver`. Gazebo uses a rigid target box and pursuer sphere with a
contact sensor; an additional continuous sphere/box sweep prevents tunnelling
between 30 Hz poses. The former 3 m center-distance threshold is retained only
as a separately logged proximity metric and no longer declares physical
contact. The visual
Kalman / proportional-navigation stage controls yaw and climb after handoff.
For crossing prediction, bounded lateral oscillation is not extrapolated as
constant lateral velocity; radar uses nominal along-track speed. Terminal course
lock requires a large, centered box and low visual line-of-sight rate.

```bash
# Complete native run (local workstation or SLURM auto-detection)
bash run_intercept.sh

# Lower-resolution full-trajectory test
bash run_intercept.sh --smoke

# Force local execution and override values
bash run_intercept.sh --local --target-speed-kmh 300 --pursuer-speed-kmh 400 \
  --radar-radius-m 7000 --closest-approach-m 3000 --collision-distance-m 3 \
  --miss-abort-arm-distance-m 1500 --miss-abort-growth-m 50 \
  --miss-abort-consecutive-frames 15
```

Configuration is in `configs/intercept.yaml`; outputs are stored in
`recordings/intercept_<run-id>/`.

Every interception run now writes two complete color-coded recordings,
`intercept_rgb.mp4` and `radar_topdown.mp4`. The top-down view preserves the
complete trajectory and colors the pursuer path by phase. Matching camera and
top-down clips for `standby`, `radar_guidance`, `camera_candidate`,
`camera_yolo` and `camera_confirmed` are stored below `videos/`. Exact frame
counts and BGR colors are recorded in `phase_manifest.json`. Per-frame stage
timings are present in `frames.jsonl`; `performance_report.md` summarizes
Gazebo/render wait, acquisition, YOLO, tracking/guidance, annotation, encoding,
overall FPS and real-time factor.

## Active 7-case interception suite

`configs/tracking_suite.yaml` defines seven isolated active interception cases
covering 300-600 km/h, near-radial center approaches, different offsets,
curves, speed changes, altitude changes and rear-aspect viewing. In simulation,
the pursuer actively flies using radar guidance followed by the latched
YOLO/camera Kalman-PN handoff and ends on physical collider contact, miss
detection, radar exit
or timeout. Every case starts a fresh Python/Gazebo process tree, and the case
runner terminates and reaps it before starting the next case.

```bash
# One GPU-SLURM allocation, 7 sequential fresh simulations
bash run_tracking_suite.sh --slurm

# Validate the matrix without starting Gazebo
bash scripts/run_tracking_suite_native.sh --dry-run
```

Outputs and a combined `summary.json` are written below
`recordings/tracking_suite_<run-id>/`.

All benchmark CLI options from the source project remain available, including
`--start-distance-m`, `--speeds-kmh`, `--fovs-deg`, `--rgb-resolutions`,
`--fps-values`, `--imgsz-values` and `--exposure-denominators`.

Show the complete CLI without starting Gazebo:

```bash
source scripts/env.sh
./tools/pixi run --locked python scripts/benchmark.py --help
```

Outputs are written only below `recordings/run_<SLURM_JOB_ID>/`. Every Gazebo
and bridge subprocess is placed in its own process group and is stopped/reaped
by the benchmark's `finally` cleanup on success or failure. SLURM cleans the
allocation cgroup after cancellation or timeout.
