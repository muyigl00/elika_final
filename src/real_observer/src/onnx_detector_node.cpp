#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <shahed_real_interfaces/msg/target_detection.hpp>

namespace {
struct Letterbox {
  cv::Mat image;
  double scale;
  int offset_x;
  int offset_y;
};

Letterbox letterbox(const cv::Mat &source, int size) {
  const double scale = std::min(
      static_cast<double>(size) / source.cols,
      static_cast<double>(size) / source.rows);
  const int width = std::max(1, static_cast<int>(std::round(source.cols * scale)));
  const int height = std::max(1, static_cast<int>(std::round(source.rows * scale)));
  const int x = (size - width) / 2;
  const int y = (size - height) / 2;
  cv::Mat output(size, size, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::Mat resized;
  cv::resize(source, resized, cv::Size(width, height), 0.0, 0.0, cv::INTER_LINEAR);
  resized.copyTo(output(cv::Rect(x, y, width, height)));
  return {output, scale, x, y};
}
}  // namespace

class OnnxDetectorNode final : public rclcpp::Node {
 public:
  OnnxDetectorNode() : Node("shahed_onnx_detector") {
    const auto model = declare_parameter<std::string>("model_path", "");
    image_topic_ = declare_parameter<std::string>("image_topic", "/camera/image_raw");
    const auto output_topic = declare_parameter<std::string>(
        "detection_topic", "/shahed/detection");
    target_class_id_ = declare_parameter<int>("target_class_id", 2);
    target_class_name_ = declare_parameter<std::string>("target_class_name", "shahed");
    confidence_threshold_ = declare_parameter<double>("confidence_threshold", 0.20);
    input_size_ = declare_parameter<int>("input_size", 640);
    backend_ = declare_parameter<std::string>("backend", "opencv_cpu");
    if (model.empty()) throw std::invalid_argument("model_path parameter is required");
    net_ = cv::dnn::readNetFromONNX(model);
    if (backend_ == "opencv_cuda") {
      net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
      net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
    } else if (backend_ == "opencv_cpu") {
      net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    } else {
      throw std::invalid_argument("backend must be opencv_cpu or opencv_cuda");
    }
    publisher_ = create_publisher<shahed_real_interfaces::msg::TargetDetection>(
        output_topic, rclcpp::SensorDataQoS());
    subscription_ = create_subscription<sensor_msgs::msg::Image>(
        image_topic_, rclcpp::SensorDataQoS(),
        std::bind(&OnnxDetectorNode::image_callback, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "passive detector model=%s backend=%s input=%d topic=%s",
                model.c_str(), backend_.c_str(), input_size_, image_topic_.c_str());
  }

 private:
  void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr &message) {
    const auto started = std::chrono::steady_clock::now();
    const cv::Mat frame = cv_bridge::toCvShare(message, "bgr8")->image;
    const auto prepared = letterbox(frame, input_size_);
    cv::Mat blob = cv::dnn::blobFromImage(
        prepared.image, 1.0 / 255.0, cv::Size(input_size_, input_size_),
        cv::Scalar(), true, false, CV_32F);
    net_.setInput(blob);
    cv::Mat output = net_.forward();
    if (!output.isContinuous()) output = output.clone();
    const int rows = static_cast<int>(output.total() / 6);
    const float *values = reinterpret_cast<const float *>(output.data);
    float best_confidence = -1.0F;
    const float *best = nullptr;
    for (int row = 0; row < rows; ++row) {
      const float *candidate = values + row * 6;
      const int class_id = static_cast<int>(std::round(candidate[5]));
      if (class_id == target_class_id_ && candidate[4] >= confidence_threshold_
          && candidate[4] > best_confidence) {
        best_confidence = candidate[4];
        best = candidate;
      }
    }
    shahed_real_interfaces::msg::TargetDetection detection;
    detection.header = message->header;
    detection.image_width = message->width;
    detection.image_height = message->height;
    detection.class_id = -1;
    detection.class_name = "none";
    detection.backend = backend_;
    if (best != nullptr) {
      const auto map_x = [&](float value) {
        return std::clamp((value - prepared.offset_x) / prepared.scale,
                          0.0, static_cast<double>(frame.cols));
      };
      const auto map_y = [&](float value) {
        return std::clamp((value - prepared.offset_y) / prepared.scale,
                          0.0, static_cast<double>(frame.rows));
      };
      const double x1 = map_x(best[0]);
      const double y1 = map_y(best[1]);
      const double x2 = map_x(best[2]);
      const double y2 = map_y(best[3]);
      detection.center_x_px = static_cast<float>((x1 + x2) / 2.0);
      detection.center_y_px = static_cast<float>((y1 + y2) / 2.0);
      detection.width_px = static_cast<float>(std::max(0.0, x2 - x1));
      detection.height_px = static_cast<float>(std::max(0.0, y2 - y1));
      detection.confidence = best_confidence;
      detection.class_id = target_class_id_;
      detection.class_name = target_class_name_;
    }
    detection.inference_ms = static_cast<float>(
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count());
    publisher_->publish(detection);
  }

  cv::dnn::Net net_;
  std::string image_topic_;
  std::string target_class_name_;
  std::string backend_;
  int target_class_id_;
  int input_size_;
  double confidence_threshold_;
  rclcpp::Publisher<shahed_real_interfaces::msg::TargetDetection>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<OnnxDetectorNode>());
  } catch (const std::exception &error) {
    std::cerr << "[ONNX_DETECTOR] " << error.what() << '\n';
    rclcpp::shutdown();
    return 2;
  }
  rclcpp::shutdown();
  return 0;
}
