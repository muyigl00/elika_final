# Real-system scope

This project is a passive sensing, tracking and hardware-in-the-loop test bed.
It intentionally contains no actuator, autopilot, offboard-control or collision
command publisher.

Implemented real inputs:

- timestamped RGB images and `CameraInfo`;
- timestamped radar target position/velocity as `nav_msgs/Odometry`;
- own-vehicle odometry;
- gimbal roll/pitch/yaw;
- recorded Gazebo data replayed through the exact same ROS topics.

Implemented processing:

- C++ OpenCV-DNN inference of the supplied 640x640 ONNX model;
- CPU backend everywhere and optional OpenCV CUDA FP16 where available;
- typed detection messages with image geometry, confidence, backend and latency;
- C++ 3D constant-velocity Kalman filtering;
- radar initialization followed by camera/YOLO world-bearing updates;
- sensor freshness checks and monotonic timestamp rejection;
- passive closest-point-of-approach estimation;
- diagnostics, rosbag recording and deterministic simulation replay.

The only output is an advisory `TrackingReport` plus diagnostics. A real test
must begin with recorded data, then a bench camera/radar setup, and finally a
supervised non-flying sensor test. Actuation is outside this project.
