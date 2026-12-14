# Analysis of the 4K early-acquisition bottleneck

## Terminology correction

Ultralytics YOLO preprocessing took 1.22 ms at 1920 input. The 56.98 ms
stage previously called the preprocessing bottleneck is the separate
image-only `EarlyAcquisition` stage. It runs before YOLO and searches the
entire 3840x2160 image for small moving blobs.

## Operations performed for every 4K frame

1. BGR to grayscale conversion.
2. Absolute difference to the previous frame.
3. Conversion of the float32 running background to uint8.
4. Absolute difference to the running background.
5. Pixel-wise maximum of both differences.
6. Binary threshold.
7. `connectedComponentsWithStats` over all 8.29 million pixels.
8. Blob filtering and scoring.
9. Previous-frame copy and float32 background update.

The label image produced by connected components alone is about 31.6 MiB
(3840 * 2160 * four bytes). Together the operations repeatedly stream well
over 100 MiB per frame through memory.

## Reproduction and sub-profile

The original L40S run measured 56.98 ms mean for `EarlyAcquisition` and about
108.8% process CPU on a one-core basis. A follow-up profile on the same video
and frames reproduced the single-thread behavior:

| Implementation / scale | Connected-component step | Whole acquisition |
|---|---:|---:|
| Default CCL, full 4K, 1 thread | 48.01 ms | 54.62 ms |
| Default CCL, full 4K, 2 threads | 28.93 ms | 35.14 ms |
| Default CCL, full 4K, 4 threads | 22.13 ms | 30.05 ms |
| Default CCL, full 4K, 8 threads | 14.24 ms | 21.52 ms |

The exact timings are host- and OpenCV-build-specific, but they identify
`connectedComponentsWithStats` as roughly 84-87% of the stage.

Alternative segmentation measurements at one OpenCV thread:

| Image | Default CCL | CCL_GRANA | findContours |
|---|---:|---:|---:|
| 3840x2160 | 48.39 ms | 16.33 ms | 1.30 ms |
| 1920x1080 | 11.49 ms | 3.44 ms | 0.28 ms |
| 960x540 | 2.85 ms | 0.86 ms | 0.09 ms |

`findContours` is not a drop-in semantic equivalent: adjacent blobs can merge
and single-pixel contour area needs special handling. Detection regressions
must therefore be evaluated before replacing connected components.

## Recommended solution order

1. Use the radar-predicted native-pixel ROI. Do not segment all of 4K.
2. Run early acquisition asynchronously at 5-10 Hz in a bounded latest-frame
   queue, and disable it after the semantic optical handoff is latched.
3. Use CCL_GRANA or a carefully validated contour implementation.
4. Explicitly set and record the OpenCV thread count; reserve CPU cores for ROS,
   the camera driver and safety logic.
5. If radar ROI is temporarily unavailable, search a downsampled image but
   preserve tiny bright/moving points using max pooling rather than ordinary
   area interpolation, then crop YOLO input from the original-resolution frame.
6. Avoid the float32 full-frame background conversion on every frame, reduce
   its update rate, and minimize frame copies / use zero-copy camera buffers.

Merely adding threads is insufficient: the eight-thread measurement still
leaves about 21.5 ms acquisition plus YOLO, decode, tracking and camera-driver
work. ROI reduction and asynchronous execution provide the required reserve.
