#include "shahed_real/observer_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shahed_real {
namespace {
void require_positive(double value, const char *name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string(name) + " must be finite and positive");
  }
}
}  // namespace

Vec3 operator+(const Vec3 &a, const Vec3 &b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vec3 operator-(const Vec3 &a, const Vec3 &b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vec3 operator*(const Vec3 &value, double scalar) {
  return {value.x * scalar, value.y * scalar, value.z * scalar};
}
double dot(const Vec3 &a, const Vec3 &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
double norm(const Vec3 &value) { return std::sqrt(dot(value, value)); }

ConstantVelocityKalman3D::ConstantVelocityKalman3D(double acceleration_std_mps2)
    : acceleration_variance_(acceleration_std_mps2 * acceleration_std_mps2) {
  require_positive(acceleration_std_mps2, "acceleration_std_mps2");
}

void ConstantVelocityKalman3D::initialize(
    const Vec3 &position_m, const Vec3 &velocity_mps,
    double position_std_m, double velocity_std_mps) {
  require_positive(position_std_m, "position_std_m");
  require_positive(velocity_std_mps, "velocity_std_mps");
  const std::array<double, 3> positions{position_m.x, position_m.y, position_m.z};
  const std::array<double, 3> velocities{velocity_mps.x, velocity_mps.y, velocity_mps.z};
  for (std::size_t index = 0; index < axes_.size(); ++index) {
    axes_[index] = {positions[index], velocities[index],
                    position_std_m * position_std_m, 0.0, 0.0,
                    velocity_std_mps * velocity_std_mps};
  }
  initialized_ = true;
}

void ConstantVelocityKalman3D::predict_axis(Axis &axis, double dt_s) {
  axis.position += axis.velocity * dt_s;
  const double old_p00 = axis.p00;
  const double old_p01 = axis.p01;
  const double old_p10 = axis.p10;
  const double old_p11 = axis.p11;
  const double dt2 = dt_s * dt_s;
  const double dt3 = dt2 * dt_s;
  const double dt4 = dt2 * dt2;
  axis.p00 = old_p00 + dt_s * (old_p01 + old_p10) + dt2 * old_p11
             + 0.25 * dt4 * acceleration_variance_;
  axis.p01 = old_p01 + dt_s * old_p11 + 0.5 * dt3 * acceleration_variance_;
  axis.p10 = old_p10 + dt_s * old_p11 + 0.5 * dt3 * acceleration_variance_;
  axis.p11 = old_p11 + dt2 * acceleration_variance_;
}

void ConstantVelocityKalman3D::predict(double dt_s) {
  if (!initialized_) throw std::logic_error("Kalman filter is not initialized");
  require_positive(dt_s, "dt_s");
  for (auto &axis : axes_) predict_axis(axis, dt_s);
}

void ConstantVelocityKalman3D::update_axis(
    Axis &axis, double measurement, double variance) {
  const double innovation = measurement - axis.position;
  const double denominator = axis.p00 + variance;
  const double k0 = axis.p00 / denominator;
  const double k1 = axis.p10 / denominator;
  const double old_p00 = axis.p00;
  const double old_p01 = axis.p01;
  axis.position += k0 * innovation;
  axis.velocity += k1 * innovation;
  axis.p00 = (1.0 - k0) * old_p00;
  axis.p01 = (1.0 - k0) * old_p01;
  axis.p10 = axis.p01;
  axis.p11 -= k1 * old_p01;
}

void ConstantVelocityKalman3D::update_position(
    const Vec3 &position_m, double measurement_std_m) {
  if (!initialized_) throw std::logic_error("Kalman filter is not initialized");
  require_positive(measurement_std_m, "measurement_std_m");
  const double variance = measurement_std_m * measurement_std_m;
  update_axis(axes_[0], position_m.x, variance);
  update_axis(axes_[1], position_m.y, variance);
  update_axis(axes_[2], position_m.z, variance);
}

TrackState ConstantVelocityKalman3D::state() const {
  if (!initialized_) return {};
  return {true,
          {axes_[0].position, axes_[1].position, axes_[2].position},
          {axes_[0].velocity, axes_[1].velocity, axes_[2].velocity}};
}

ClosestApproach predict_closest_approach(
    const Vec3 &own_position_m, const Vec3 &own_velocity_mps,
    const Vec3 &target_position_m, const Vec3 &target_velocity_mps,
    double horizon_s) {
  require_positive(horizon_s, "horizon_s");
  const Vec3 relative_position = target_position_m - own_position_m;
  const Vec3 relative_velocity = target_velocity_mps - own_velocity_mps;
  const double speed_squared = dot(relative_velocity, relative_velocity);
  double time_s = 0.0;
  if (speed_squared > 1e-12) {
    time_s = std::clamp(-dot(relative_position, relative_velocity) / speed_squared,
                        0.0, horizon_s);
  }
  const Vec3 at_cpa = relative_position + relative_velocity * time_s;
  return {time_s, norm(at_cpa), at_cpa};
}

Vec3 camera_detection_world_ray(
    double pixel_x, double pixel_y, double image_width, double image_height,
    double focal_px, double camera_yaw_rad, double camera_pitch_rad) {
  require_positive(image_width, "image_width");
  require_positive(image_height, "image_height");
  require_positive(focal_px, "focal_px");
  const double horizontal = std::atan2(pixel_x - image_width / 2.0, focal_px);
  const double vertical_down = std::atan2(pixel_y - image_height / 2.0, focal_px);
  const double yaw = camera_yaw_rad - horizontal;
  const double elevation = -(camera_pitch_rad + vertical_down);
  return {std::cos(elevation) * std::cos(yaw),
          std::cos(elevation) * std::sin(yaw), std::sin(elevation)};
}

FreshnessMonitor::FreshnessMonitor(double timeout_s) : timeout_s_(timeout_s) {
  require_positive(timeout_s, "timeout_s");
}
void FreshnessMonitor::observe(double monotonic_time_s) {
  if (!std::isfinite(monotonic_time_s) || monotonic_time_s < 0.0) {
    throw std::invalid_argument("observation time must be finite and non-negative");
  }
  if (last_observation_s_ >= 0.0 && monotonic_time_s < last_observation_s_) {
    throw std::invalid_argument("observation timestamps must be monotonic");
  }
  last_observation_s_ = monotonic_time_s;
}
bool FreshnessMonitor::fresh(double monotonic_time_s) const {
  return last_observation_s_ >= 0.0 && age_s(monotonic_time_s) <= timeout_s_;
}
double FreshnessMonitor::age_s(double monotonic_time_s) const {
  if (last_observation_s_ < 0.0) return std::numeric_limits<double>::infinity();
  return std::max(0.0, monotonic_time_s - last_observation_s_);
}

}  // namespace shahed_real
