# macOS / Apple-Silicon port

## Supported scope

The supported Mac target is Apple Silicon (`arm64`). The project uses one
Pixi environment from `macos/pixi.toml`. YOLO runs through PyTorch MPS / Metal;
CUDA, TensorRT, `nvidia-smi` and SLURM are unavailable on macOS.

The deterministic video replay, YOLO, acquisition, tracking, Kalman filters,
guidance math, tests and passive ROS observer are the primary supported path.
ROS 2 Jazzy and Gazebo Harmonic packages exist for `osx-arm64`, but the full
camera simulation remains an experimental path because Gazebo's macOS GUI and
rendering support is best-effort.

## Install

Prerequisites:

```bash
xcode-select --install
git clone <repository-url>
cd elika
bash scripts/setup_macos.sh
```

No CUDA, NVIDIA driver, Docker, Apptainer or system ROS installation is used.

## Run the measured pipeline

Recordings are intentionally excluded from Git. The original reproducible test
input is a 43 MiB file and must be copied separately:

`recordings/tracking_suite_152922/case_01_max_right_turn_300/intercept_rgb.mp4`

Then run:

```bash
bash scripts/run_macos_pipeline.sh --source /absolute/path/input.mp4 --quick
```

The performance harness currently requires 3840x2160 input and, with its
default `--start-frame 1200`, a recording long enough to contain that frame.

Remove `--quick` for the full 300-frame profile set. Results are written under
`results/pipeline_performance_macos_<timestamp>/`.

## Build and run the passive real-sensor observer

```bash
bash scripts/build_real_macos.sh
bash scripts/macos_exec.sh bash scripts/real/launch_observer.sh
```

The C++ detector uses `opencv_cpu` on macOS. The Python replay benchmark uses
MPS. OpenCV DNN in this environment does not provide the NVIDIA CUDA backend.

## Experimental Gazebo smoke test

```bash
bash scripts/run_macos_sim.sh configs/benchmark.yaml --smoke
```

On macOS, the project omits Gazebo's Linux-only `--headless-rendering` option.
If the packaged Gazebo renderer fails, install the official Apple-Silicon
Harmonic bottle and retest the server separately:

```bash
brew tap osrf/simulation
brew trust osrf/simulation
brew install gz-harmonic
gz sim -s -v 4 shapes.sdf
```

Do not compare MPS timings directly with the L40S/CUDA report. Generate a new
Mac report and keep its hardware model and memory size with the results.
