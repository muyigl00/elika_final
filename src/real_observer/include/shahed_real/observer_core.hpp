#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace shahed_real {

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

Vec3 operator+(const Vec3 &a, const Vec3 &b);
Vec3 operator-(const Vec3 &a, const Vec3 &b);
Vec3 operator*(const Vec3 &value, double scalar);
double dot(const Vec3 &a, const Vec3 &b);
double norm(const Vec3 &value);

struct TrackState {
  bool initialized{false};
  Vec3 position_m{};
  Vec3 velocity_mps{};
};

class ConstantVelocityKalman3D {
 public:
  explicit ConstantVelocityKalman3D(double acceleration_std_mps2);
  void initialize(const Vec3 &position_m, const Vec3 &velocity_mps,
                  double position_std_m, double velocity_std_mps);
  void predict(double dt_s);
  void update_position(const Vec3 &position_m, double measurement_std_m);
  [[nodiscard]] TrackState state() const;

 private:
  struct Axis {
    double position{0.0};
    double velocity{0.0};
    double p00{1.0};
    double p01{0.0};
    double p10{0.0};
    double p11{1.0};
  };
  void predict_axis(Axis &axis, double dt_s);
  static void update_axis(Axis &axis, double measurement, double variance);
  std::array<Axis, 3> axes_{};
  double acceleration_variance_;
  bool initialized_{false};
};

struct ClosestApproach {
  double time_s{0.0};
  double distance_m{0.0};
  Vec3 relative_position_at_cpa_m{};
};

ClosestApproach predict_closest_approach(
    const Vec3 &own_position_m, const Vec3 &own_velocity_mps,
    const Vec3 &target_position_m, const Vec3 &target_velocity_mps,
    double horizon_s);

Vec3 camera_detection_world_ray(
    double pixel_x, double pixel_y, double image_width, double image_height,
    double focal_px, double camera_yaw_rad, double camera_pitch_rad);

class FreshnessMonitor {
 public:
  explicit FreshnessMonitor(double timeout_s);
  void observe(double monotonic_time_s);
  [[nodiscard]] bool fresh(double monotonic_time_s) const;
  [[nodiscard]] double age_s(double monotonic_time_s) const;

 private:
  double timeout_s_;
  double last_observation_s_{-1.0};
};

}  // namespace shahed_real
