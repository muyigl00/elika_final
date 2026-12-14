# Preprocessing optimization result

Date: 2026-11-28

## Isolated acquisition comparison

SLURM job `173916`, 8 reserved CPU cores, 3840x2160 input, 90 measured
frames per variant. Decode, YOLO, Gazebo and video output were excluded.

| Variant | Search rate | Mean per camera frame | Mean processed frame | Worker load |
|---|---:|---:|---:|---:|
| Historical full-frame/default CCL | 30 Hz | 30.27 ms | 30.27 ms | 90.8% |
| Full-frame GRANA | 30 Hz | 25.42 ms | 25.42 ms | 76.3% |
| 1920x1920 native ROI + GRANA | 30 Hz | 11.35 ms | 11.35 ms | 34.1% |
| 960x960 native ROI + GRANA | 30 Hz | 3.10 ms | 3.10 ms | 9.3% |
| 640x640 native ROI + GRANA | 30 Hz | 1.48 ms | 1.48 ms | 4.4% |
| 960x960 ROI + GRANA | 10 Hz | 1.07 ms | 3.20 ms | 3.2% |
| 960x960 + GRANA + background every third search | 10 Hz | 1.04 ms | 3.11 ms | 3.1% |

The combined experimental variant is about 29.1 times cheaper per camera
frame than the historical full-frame path. The 640 ROI is faster but was not
selected because its smaller search margin is less tolerant of radar/gimbal
error. Updating the background every third search saves only about 0.03 ms per
camera frame and was not enabled because it changes adaptation behaviour for a
negligible gain.

## Complete GPU replay comparison

Both rows use the same 300 frames, 1920x1920 FP16 YOLO at a requested 30 Hz,
the same L40S model and the same recorded 4K input. The new result is SLURM job
`173921`; the historical result is `165268`.

| Metric | Historical | Optimized | Change |
|---|---:|---:|---:|
| Pipeline throughput | 14.05 FPS | 62.54 FPS | 4.45x |
| Frame mean latency | 71.27 ms | 15.95 ms | -77.6% |
| Frame p95 latency | 74.41 ms | 18.34 ms | -75.4% |
| Early acquisition mean | 56.88 ms | 0.86 ms | -98.5% |
| YOLO wall time | 7.62 ms | 8.12 ms | similar |
| Detection frames | 89/300 | 110/300 | +21 frames |
| Detection-hit rate* | 29.7% | 36.7% | +7.0 points |
| Process CPU, one-core basis | 109.8% | 132.4% | higher throughput |
| Mean GPU utilization | 6.5% | 29.6% | GPU no longer CPU-starved |

\* This is a pipeline sanity measure on one annotated recording, not mAP or a
formal accuracy result.

## Enabled production settings

- `opencv_threads: 2`, based on the isolated thread benchmark.
- `connected_components_algorithm: grana`.
- Native 960x960 acquisition ROI. In the interception simulation the radar
  estimate and filtered gimbal keep the predicted target near image center;
  the original 4K pixels are cropped without downsampling.
- Acquisition at 10 Hz (`processing_interval_frames: 3`) while the camera
  remains 30 FPS.
- Acquisition is bypassed after the stable semantic camera handoff. YOLO and
  the visual Kalman filters remain responsible for tracking/navigation.
- A one-slot asynchronous worker was not enabled: after ROI optimization the
  acquisition worker load is only about 3%, so threading would add state age,
  synchronization and shutdown complexity without a material speed benefit.
- Max-pool/downsample fallback and `findContours` were not enabled because they
  change one-pixel blob semantics. The native-pixel ROI is both faster enough
  and safer for small targets.

## Files

- Isolated raw result: `results/preprocessing_optimizations_173916/result.json`
- Complete raw result: `results/pipeline_performance_173921/result.json`
- Reproducible benchmark: `scripts/benchmark_preprocessing_optimizations.py`
- SLURM launcher: `scripts/benchmark_preprocessing_optimizations.slurm`
