# Preprocessing thread report

Date: 2026-11-28
SLURM job: `173915` on `gpu119`
Resources: 8 reserved CPU cores, 16 GiB RAM
Input: 3840x2160 recording, 60 measured frames plus 10 warm-up frames per setting

The benchmark measures only the exact `EarlyAcquisition.update()` stage.
Video decoding, YOLO, Gazebo and video writing are excluded. OpenCV `0` means
internal parallelism disabled and is therefore effectively one worker.

| Requested threads | Effective threads | Mean ms | p95 ms | Stage FPS | Mean CPU cores used |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 55.98 | 58.89 | 17.9 | 1.02 |
| 1 | 1 | 56.59 | 58.91 | 17.7 | 1.02 |
| 2 | 2 | 48.71 | 51.00 | 20.5 | 1.03 |
| 4 | 4 | 49.94 | 51.96 | 20.0 | 1.03 |
| 8 | 8 | 50.65 | 52.74 | 19.7 | 1.03 |

## Result

Two requested threads are fastest for the current OpenCV build and exact 4K
algorithm. They improve the stage by 7.27 ms or about 13.0% compared with the
Ultralytics/OpenCV zero-thread state. Four and eight do not improve throughput,
because the dominant connected-component pass does not scale further in this
build and the workload is memory-intensive.

The project default is therefore `acquisition.opencv_threads: 2`. This setting
must be benchmarked again on the deployment mini-PC because OpenCV threading,
CPU topology and memory bandwidth are platform-specific.

Threading alone is not sufficient for 30 FPS. Using the earlier complete L40S
pipeline result as a projection, replacing 56.88 ms acquisition with 48.71 ms
reduces total latency from about 71.27 to 63.10 ms, or from roughly 14.0 to
15.8 FPS. The important next optimization remains processing a radar-cued
native-resolution ROI instead of connected components over the complete 4K
frame.

Reproduce on SLURM:

```bash
sbatch scripts/benchmark_preprocessing_threads.slurm
```

Local or deployment hardware:

```bash
python scripts/benchmark_preprocessing_threads.py \
  --source /path/to/3840x2160.mp4 --threads 0,1,2,4,8
```
