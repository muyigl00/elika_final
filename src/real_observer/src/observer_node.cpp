#include "shahed_real/observer_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <string>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <shahed_real_interfaces/msg/target_detection.hpp>
#include <shahed_real_interfaces/msg/tracking_report.hpp>

namespace {
shahed_real::Vec3 position_of(const nav_msgs::msg::Odometry &message) {
  return {message.pose.pose.position.x, message.pose.pose.position.y,
          message.pose.pose.position.z};
}
shahed_real::Vec3 velocity_of(const nav_msgs::msg::Odometry &message) {
  return {message.twist.twist.linear.x, message.twist.twist.linear.y,
          message.twist.twist.linear.z};
}
diagnostic_msgs::msg::KeyValue value(const std::string &key, const std::string &text) {
  diagnostic_msgs::msg::KeyValue result;
  result.key = key;
  result.value = text;
  return result;
}
}  // namespace

class ObserverNode final : public rclcpp::Node {
 public:
  ObserverNode()
      : Node("shahed_real_observer"),
        filter_(declare_parameter<double>("kalman_acceleration_std_mps2", 12.0)),
        radar_freshness_(declare_parameter<double>("radar_timeout_s", 0.5)),
        odometry_freshness_(declare_parameter<double>("odometry_timeout_s", 0.2)),
        detection_freshness_(declare_parameter<double>("detection_timeout_s", 0.5)) {
    radar_noise_m_ = declare_parameter<double>("radar_position_std_m", 5.0);
    vision_noise_fraction_ = declare_parameter<double>("vision_range_noise_fraction", 0.05);
    vision_min_noise_m_ = declare_parameter<double>("vision_min_position_std_m", 2.0);
    confidence_threshold_ = declare_parameter<double>("confidence_threshold", 0.20);
    cpa_horizon_s_ = declare_parameter<double>("cpa_horizon_s", 120.0);
    stable_hits_required_ = declare_parameter<int>("stable_detection_hits", 3);
    stable_window_size_ = declare_parameter<int>("stable_detection_window", 5);
    target_class_id_ = declare_parameter<int>("target_class_id", 2);
    frame_id_ = declare_parameter<std::string>("world_frame", "map");

    const auto radar_topic = declare_parameter<std::string>(
        "radar_topic", "/radar/target_odometry");
    const auto own_topic = declare_parameter<std::string>(
        "own_odometry_topic", "/vehicle/odometry");
    const auto detection_topic = declare_parameter<std::string>(
        "detection_topic", "/shahed/detection");
    const auto camera_info_topic = declare_parameter<std::string>(
        "camera_info_topic", "/camera/camera_info");
    const auto gimbal_topic = declare_parameter<std::string>(
        "gimbal_topic", "/camera/gimbal_rpy");
    const auto report_topic = declare_parameter<std::string>(
        "report_topic", "/shahed/tracking_report");

    radar_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        radar_topic, rclcpp::SensorDataQoS(),
        std::bind(&ObserverNode::radar_callback, this, std::placeholders::_1));
    own_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        own_topic, rclcpp::SensorDataQoS(),
        std::bind(&ObserverNode::own_callback, this, std::placeholders::_1));
    detection_subscription_ =
        create_subscription<shahed_real_interfaces::msg::TargetDetection>(
            detection_topic, rclcpp::SensorDataQoS(),
            std::bind(&ObserverNode::detection_callback, this, std::placeholders::_1));
    camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        camera_info_topic, rclcpp::SensorDataQoS(),
        std::bind(&ObserverNode::camera_info_callback, this, std::placeholders::_1));
    gimbal_subscription_ = create_subscription<geometry_msgs::msg::Vector3Stamped>(
        gimbal_topic, rclcpp::SensorDataQoS(),
        std::bind(&ObserverNode::gimbal_callback, this, std::placeholders::_1));
    report_publisher_ = create_publisher<shahed_real_interfaces::msg::TrackingReport>(
        report_topic, 10);
    diagnostics_publisher_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "/diagnostics", 10);
    timer_ = create_wall_timer(
        std::chrono::milliseconds(100), std::bind(&ObserverNode::publish_report, this));
    RCLCPP_WARN(get_logger(),
                "PASSIVE OBSERVER ONLY: this node has no actuator or autopilot publisher");
  }

 private:
  double now_seconds() const { return now().seconds(); }

  void advance_filter(double time_s) {
    if (!filter_.state().initialized) return;
    if (last_filter_time_s_ >= 0.0) {
      const double dt = time_s - last_filter_time_s_;
      if (dt > 1e-6 && dt < 2.0) filter_.predict(dt);
    }
    last_filter_time_s_ = time_s;
  }

  void own_callback(const nav_msgs::msg::Odometry::ConstSharedPtr message) {
    own_position_ = position_of(*message);
    own_velocity_ = velocity_of(*message);
    have_own_state_ = true;
    odometry_freshness_.observe(now_seconds());
  }

  void radar_callback(const nav_msgs::msg::Odometry::ConstSharedPtr message) {
    const double time_s = now_seconds();
    radar_freshness_.observe(time_s);
    latest_radar_position_ = position_of(*message);
    latest_radar_velocity_ = velocity_of(*message);
    have_radar_state_ = true;
    if (mode_ == "VISION") return;
    if (!filter_.state().initialized) {
      filter_.initialize(latest_radar_position_, latest_radar_velocity_, radar_noise_m_, 20.0);
      last_filter_time_s_ = time_s;
    } else {
      advance_filter(time_s);
      filter_.update_position(latest_radar_position_, radar_noise_m_);
    }
    mode_ = "RADAR";
  }

  void camera_info_callback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
    image_width_ = message->width;
    image_height_ = message->height;
    focal_px_ = message->k[0];
    have_camera_info_ = image_width_ > 0 && image_height_ > 0 && focal_px_ > 0.0;
  }

  void gimbal_callback(const geometry_msgs::msg::Vector3Stamped::ConstSharedPtr message) {
    camera_pitch_rad_ = message->vector.y;
    camera_yaw_rad_ = message->vector.z;
    have_gimbal_ = true;
  }

  void detection_callback(
      const shahed_real_interfaces::msg::TargetDetection::ConstSharedPtr message) {
    const double time_s = now_seconds();
    const bool hit = message->class_id == target_class_id_
                     && message->confidence >= confidence_threshold_
                     && message->width_px > 1.0F;
    detection_window_.push_back(hit);
    while (static_cast<int>(detection_window_.size()) > stable_window_size_) {
      detection_window_.pop_front();
    }
    if (!hit) {
      return;
    }
    detection_freshness_.observe(time_s);
    latest_confidence_ = message->confidence;
    if (!have_own_state_ || !have_camera_info_ || !have_gimbal_
        || !filter_.state().initialized) return;

    advance_filter(time_s);
    const auto predicted = filter_.state();
    const double predicted_range = shahed_real::norm(predicted.position_m - own_position_);
    if (reference_range_m_ <= 0.0) {
      reference_range_m_ = predicted_range;
      reference_bbox_width_px_ = message->width_px;
    }
    const double raw_range = reference_range_m_ * reference_bbox_width_px_
                             / std::max(1.0, static_cast<double>(message->width_px));
    const double range = std::clamp(raw_range, 0.5 * predicted_range,
                                    1.5 * predicted_range);
    const auto ray = shahed_real::camera_detection_world_ray(
        message->center_x_px, message->center_y_px,
        message->image_width > 0 ? message->image_width : image_width_,
        message->image_height > 0 ? message->image_height : image_height_,
        focal_px_, camera_yaw_rad_, camera_pitch_rad_);
    const auto measurement = own_position_ + ray * range;
    const double noise = std::max(vision_min_noise_m_, vision_noise_fraction_ * range);
    filter_.update_position(measurement, noise);
    const int hits = static_cast<int>(std::count(
        detection_window_.begin(), detection_window_.end(), true));
    if (hits >= stable_hits_required_) mode_ = "VISION";
  }

  void publish_report() {
    const double time_s = now_seconds();
    const bool radar_ok = radar_freshness_.fresh(time_s);
    const bool odometry_ok = odometry_freshness_.fresh(time_s);
    const bool detection_ok = detection_freshness_.fresh(time_s);
    const auto track = filter_.state();
    if (mode_ == "VISION" && !detection_ok) mode_ = "LOST";

    shahed_real_interfaces::msg::TrackingReport report;
    report.header.stamp = now();
    report.header.frame_id = frame_id_;
    report.mode = mode_;
    report.source = mode_ == "VISION" ? "YOLO_CAMERA" :
                    mode_ == "RADAR" ? "RADAR" : "NONE";
    report.radar_fresh = radar_ok;
    report.odometry_fresh = odometry_ok;
    report.detection_fresh = detection_ok;
    report.track_valid = track.initialized && odometry_ok;
    report.detection_confidence = static_cast<float>(latest_confidence_);
    if (track.initialized) {
      report.target_position_m.x = track.position_m.x;
      report.target_position_m.y = track.position_m.y;
      report.target_position_m.z = track.position_m.z;
      report.target_velocity_mps.x = track.velocity_mps.x;
      report.target_velocity_mps.y = track.velocity_mps.y;
      report.target_velocity_mps.z = track.velocity_mps.z;
    }
    if (report.track_valid) {
      const auto cpa = shahed_real::predict_closest_approach(
          own_position_, own_velocity_, track.position_m, track.velocity_mps,
          cpa_horizon_s_);
      report.closest_approach_time_s = cpa.time_s;
      report.closest_approach_distance_m = cpa.distance_m;
      report.status = "ADVISORY_ONLY_NO_ACTUATION";
    } else {
      report.closest_approach_time_s = -1.0;
      report.closest_approach_distance_m = -1.0;
      report.status = "STALE_OR_INCOMPLETE_INPUT";
    }
    report_publisher_->publish(report);

    diagnostic_msgs::msg::DiagnosticArray diagnostics;
    diagnostics.header = report.header;
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "shahed_real_observer/input_freshness";
    status.hardware_id = "passive-observer";
    status.level = report.track_valid
                       ? diagnostic_msgs::msg::DiagnosticStatus::OK
                       : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    status.message = report.status;
    status.values = {
        value("mode", mode_), value("radar_fresh", radar_ok ? "true" : "false"),
        value("odometry_fresh", odometry_ok ? "true" : "false"),
        value("detection_fresh", detection_ok ? "true" : "false"),
        value("actuator_output", "DISABLED_NOT_IMPLEMENTED")};
    diagnostics.status.push_back(status);
    diagnostics_publisher_->publish(diagnostics);
  }

  shahed_real::ConstantVelocityKalman3D filter_;
  shahed_real::FreshnessMonitor radar_freshness_;
  shahed_real::FreshnessMonitor odometry_freshness_;
  shahed_real::FreshnessMonitor detection_freshness_;
  shahed_real::Vec3 own_position_{};
  shahed_real::Vec3 own_velocity_{};
  shahed_real::Vec3 latest_radar_position_{};
  shahed_real::Vec3 latest_radar_velocity_{};
  bool have_own_state_{false};
  bool have_radar_state_{false};
  bool have_camera_info_{false};
  bool have_gimbal_{false};
  double radar_noise_m_{5.0};
  double vision_noise_fraction_{0.05};
  double vision_min_noise_m_{2.0};
  double confidence_threshold_{0.2};
  double cpa_horizon_s_{120.0};
  double last_filter_time_s_{-1.0};
  double reference_range_m_{-1.0};
  double reference_bbox_width_px_{-1.0};
  double latest_confidence_{0.0};
  double focal_px_{0.0};
  double camera_yaw_rad_{0.0};
  double camera_pitch_rad_{0.0};
  int stable_hits_required_{3};
  int stable_window_size_{5};
  int target_class_id_{2};
  uint32_t image_width_{0};
  uint32_t image_height_{0};
  std::string mode_{"STANDBY"};
  std::string frame_id_{"map"};
  std::deque<bool> detection_window_{};

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr radar_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr own_subscription_;
  rclcpp::Subscription<shahed_real_interfaces::msg::TargetDetection>::SharedPtr
      detection_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr gimbal_subscription_;
  rclcpp::Publisher<shahed_real_interfaces::msg::TrackingReport>::SharedPtr
      report_publisher_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObserverNode>());
  rclcpp::shutdown();
  return 0;
}
