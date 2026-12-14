#include "shahed_real/observer_core.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using shahed_real::ConstantVelocityKalman3D;
using shahed_real::FreshnessMonitor;
using shahed_real::Vec3;

int main() {
  const auto check = [](bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
  };
  ConstantVelocityKalman3D filter(3.0);
  filter.initialize({0.0, 0.0, 100.0}, {10.0, 0.0, 2.0}, 5.0, 4.0);
  for (int step = 1; step <= 30; ++step) {
    filter.predict(0.1);
    filter.update_position({static_cast<double>(step), 2.0, 100.0 + 0.2 * step}, 2.0);
  }
  const auto state = filter.state();
  check(state.initialized, "Kalman did not initialize");
  check(std::abs(state.position_m.x - 30.0) < 1.5, "Kalman x mismatch");
  check(std::abs(state.position_m.z - 106.0) < 1.5, "Kalman z mismatch");

  const auto cpa = shahed_real::predict_closest_approach(
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0},
      {100.0, 20.0, 0.0}, {-10.0, 0.0, 0.0}, 20.0);
  check(std::abs(cpa.time_s - 5.0) < 1e-9, "CPA time mismatch");
  check(std::abs(cpa.distance_m - 20.0) < 1e-9, "CPA distance mismatch");

  const auto ray = shahed_real::camera_detection_world_ray(
      1920.0, 1080.0, 3840.0, 2160.0, 14500.0,
      M_PI / 2.0, -10.0 * M_PI / 180.0);
  check(std::abs(ray.x) < 1e-9, "camera ray x mismatch");
  check(ray.y > 0.98, "camera ray y mismatch");
  check(ray.z > 0.17, "camera ray z mismatch");

  FreshnessMonitor monitor(0.2);
  check(!monitor.fresh(1.0), "empty freshness monitor is fresh");
  monitor.observe(1.0);
  check(monitor.fresh(1.19), "fresh observation rejected");
  check(!monitor.fresh(1.21), "stale observation accepted");
  std::cout << "observer-core-tests: OK\n";
  return 0;
}
