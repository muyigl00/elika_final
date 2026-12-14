# UNRESOLVED / NOT COMPLETED

- Real radar, camera, gimbal and vehicle drivers are hardware-specific and have
  not been exercised here. The ROS 2 input contracts are implemented, but their
  drivers must publish the documented topics and timestamps.
- Intrinsic camera calibration, camera-to-body/gimbal extrinsics and radar-to-
  world alignment must be measured on the actual platform before field data can
  be interpreted reliably.
- No actuator, autopilot, offboard-control or collision output is implemented.
  The real-system path is intentionally a passive observer/HIL test bed and
  publishes advisory tracking reports only.
- The Firefly INT8 models were compiled for RK3576, but the new C++ RKNN path
  has not yet been executed on a physical CAM-3576Q38. FPS, NPU use, RAM,
  temperature and power therefore remain target-hardware measurements.
- Continuous Gazebo and YOLO GPU-utilization logging is not yet implemented;
  the successful L40S run validated execution but not utilization percentages.
- The ROS 2 live observer still uses OpenCV-DNN/ONNX. Its detector backend must
  be connected to the supplied RKNN C++ implementation before the complete
  ROS camera path can run on the CAM-3576Q38 NPU.
- A concrete Firefly MIPI camera driver, V4L2/GStreamer capture pipeline and
  electrical zoom protocol cannot be finalized until the camera module is
  selected and available.
- The repository has no project `LICENSE` yet. Model, dataset and mesh
  redistribution rights must be confirmed before a public GitHub push.
- Long-range simulation results are not evidence of real-world detection range;
  the public dataset contains very few genuinely tiny Shahed boxes.
- BeeGFS reports a roughly five-minute file timestamp skew while compiling.
  GNU Make warns about it, but the clean reproducible build and C++ test both
  completed successfully.
