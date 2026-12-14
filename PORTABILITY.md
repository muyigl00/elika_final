# Portable Linux installation

## Supported development host

- 64-bit x86 Linux (`x86_64`)
- NVIDIA GPU with a working proprietary driver (`nvidia-smi` must succeed)
- internet access during the first installation
- about 8 GiB free space plus space for recordings
- `bash`, `curl` and `tar`

No root access, Docker, Apptainer, system CUDA, system ROS or system Python is
required. Pixi creates one project-local environment containing ROS 2 Jazzy,
Gazebo Harmonic/Ogre2, CUDA user-space libraries and Python packages. Only the
NVIDIA kernel driver comes from the host.

The complete simulation environment is currently locked for x86_64. A Jetson
Orin (`aarch64`) is the deployment target for the exported ONNX/TensorRT model,
not a host for this full Gazebo development environment.

## Transfer and install

Create a clean archive on the source machine:

```bash
bash scripts/package_portable.sh
```

Copy the resulting archive and `.sha256` file to the target, then run:

```bash
sha256sum -c elika_portable.tar.gz.sha256
tar -xzf elika_portable.tar.gz
cd elika
bash scripts/preflight.sh --require-gpu
bash scripts/setup.sh
bash scripts/verify.sh
bash scripts/verify_gpu.sh
```

The first setup downloads roughly 5 GiB. The checked-in `pixi.lock` pins the
runtime; `requirements.txt` documents only the Python subset and is not a
replacement for the ROS/Gazebo environment.

## Run without SLURM

```bash
bash run.sh --local configs/benchmark.yaml --smoke
```

For a full run, omit `--smoke`. `run.sh` automatically uses local mode when
`sbatch` is absent. Use `--slurm` to force submission on a configured cluster.

Outputs are created below `recordings/`. All project-started Gazebo/ROS bridge
processes are terminated by the benchmark cleanup on success, failure, timeout
or interruption.

## What is not portable

- `.pixi/`, caches, logs and recordings are machine-local and excluded.
- TensorRT `.engine` files are GPU-, TensorRT- and platform-specific and are
  intentionally excluded. For CAM-3576Q38, use the included RKNN models under
  `deploy/firefly/models/`.
- The supplied SLURM account, partition and GPU type are cluster-specific and
  should be overridden with `sbatch` options or edited for the destination.
