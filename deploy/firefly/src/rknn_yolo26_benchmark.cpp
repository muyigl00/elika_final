#include <rknn_api.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string model;
  std::string image;
  int runs = 100;
  int warmup = 10;
  float threshold = 0.25F;
  int target_class = 2;
};

struct Letterbox {
  cv::Mat rgb;
  float scale = 1.0F;
  int pad_x = 0;
  int pad_y = 0;
  int source_width = 0;
  int source_height = 0;
};

struct Detection {
  float x1 = 0.0F;
  float y1 = 0.0F;
  float x2 = 0.0F;
  float y2 = 0.0F;
  float confidence = 0.0F;
  int class_id = -1;
};

struct TensorLayout {
  int index = -1;
  bool channels_first = true;
  std::size_t channels = 0;
  std::size_t anchors = 0;
};

struct RunResult {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
  std::vector<Detection> detections;
};

[[noreturn]] void usage(const char* program, const std::string& error = {}) {
  if (!error.empty()) {
    std::cerr << "[FIREFLY_BENCH][CLI][ERROR] " << error << '\n';
  }
  std::cerr
      << "Usage: " << program
      << " --model MODEL.rknn --image IMAGE [--runs N] [--warmup N]"
         " [--threshold F] [--target-class N]\n";
  throw std::invalid_argument("invalid command line");
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (++i >= argc) usage(argv[0], "missing value for " + arg);
      return argv[i];
    };
    if (arg == "--model") options.model = value();
    else if (arg == "--image") options.image = value();
    else if (arg == "--runs") options.runs = std::stoi(value());
    else if (arg == "--warmup") options.warmup = std::stoi(value());
    else if (arg == "--threshold") options.threshold = std::stof(value());
    else if (arg == "--target-class") options.target_class = std::stoi(value());
    else if (arg == "--help" || arg == "-h") usage(argv[0]);
    else usage(argv[0], "unknown argument: " + arg);
  }
  if (options.model.empty() || options.image.empty()) usage(argv[0], "model and image are required");
  if (options.runs < 1 || options.warmup < 0) usage(argv[0], "invalid run count");
  if (options.threshold < 0.0F || options.threshold > 1.0F) usage(argv[0], "threshold must be 0..1");
  return options;
}

std::vector<std::uint8_t> read_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("cannot open model: " + path);
  const auto size = input.tellg();
  if (size <= 0) throw std::runtime_error("empty model: " + path);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
    throw std::runtime_error("cannot read model: " + path);
  }
  return bytes;
}

void check_rknn(int status, const std::string& operation) {
  if (status < 0) {
    throw std::runtime_error(operation + " failed with RKNN status " + std::to_string(status));
  }
}

std::string dims_string(const rknn_tensor_attr& attr) {
  std::string result;
  for (std::uint32_t i = 0; i < attr.n_dims; ++i) {
    if (i) result += 'x';
    result += std::to_string(attr.dims[i]);
  }
  return result;
}

std::pair<int, int> input_size(const rknn_tensor_attr& attr) {
  if (attr.n_dims != 4) throw std::runtime_error("expected four-dimensional model input");
  if (attr.fmt == RKNN_TENSOR_NCHW) {
    return {static_cast<int>(attr.dims[3]), static_cast<int>(attr.dims[2])};
  }
  return {static_cast<int>(attr.dims[2]), static_cast<int>(attr.dims[1])};
}

Letterbox letterbox(const cv::Mat& source, int width, int height) {
  if (source.empty()) throw std::runtime_error("input image is empty");
  Letterbox result;
  result.source_width = source.cols;
  result.source_height = source.rows;
  result.scale = std::min(static_cast<float>(width) / source.cols,
                          static_cast<float>(height) / source.rows);
  const int resized_width = std::max(1, static_cast<int>(std::round(source.cols * result.scale)));
  const int resized_height = std::max(1, static_cast<int>(std::round(source.rows * result.scale)));
  result.pad_x = (width - resized_width) / 2;
  result.pad_y = (height - resized_height) / 2;
  cv::Mat resized;
  cv::resize(source, resized, {resized_width, resized_height}, 0.0, 0.0, cv::INTER_LINEAR);
  cv::Mat padded(height, width, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(padded(cv::Rect(result.pad_x, result.pad_y, resized_width, resized_height)));
  cv::cvtColor(padded, result.rgb, cv::COLOR_BGR2RGB);
  if (!result.rgb.isContinuous()) result.rgb = result.rgb.clone();
  return result;
}

TensorLayout locate_tensor(const std::vector<rknn_tensor_attr>& attrs, std::size_t channels) {
  for (std::size_t index = 0; index < attrs.size(); ++index) {
    const auto& attr = attrs[index];
    if (attr.n_dims != 3) continue;
    if (attr.dims[1] == channels) {
      return {static_cast<int>(index), true, channels, attr.dims[2]};
    }
    if (attr.dims[2] == channels) {
      return {static_cast<int>(index), false, channels, attr.dims[1]};
    }
  }
  throw std::runtime_error("cannot locate output tensor with " + std::to_string(channels) + " channels");
}

float tensor_value(const float* data, const TensorLayout& layout,
                   std::size_t anchor, std::size_t channel) {
  return layout.channels_first
             ? data[channel * layout.anchors + anchor]
             : data[anchor * layout.channels + channel];
}

std::vector<Detection> postprocess(const std::vector<rknn_output>& outputs,
                                   const TensorLayout& score_layout,
                                   const TensorLayout& box_layout,
                                   const Letterbox& transform,
                                   float threshold, int target_class) {
  if (score_layout.anchors != box_layout.anchors) {
    throw std::runtime_error("score and box anchor counts differ");
  }
  if (target_class < 0 || static_cast<std::size_t>(target_class) >= score_layout.channels) {
    throw std::runtime_error("target class is outside model output");
  }
  const auto* scores = static_cast<const float*>(outputs.at(score_layout.index).buf);
  const auto* boxes = static_cast<const float*>(outputs.at(box_layout.index).buf);
  if (!scores || !boxes) throw std::runtime_error("RKNN returned a null output buffer");

  std::vector<Detection> detections;
  detections.reserve(64);
  for (std::size_t anchor = 0; anchor < score_layout.anchors; ++anchor) {
    int best_class = 0;
    float best_score = tensor_value(scores, score_layout, anchor, 0);
    for (std::size_t class_id = 1; class_id < score_layout.channels; ++class_id) {
      const float candidate = tensor_value(scores, score_layout, anchor, class_id);
      if (candidate > best_score) {
        best_score = candidate;
        best_class = static_cast<int>(class_id);
      }
    }
    if (best_class != target_class || best_score < threshold) continue;

    // The exported YOLO26 end-to-end head emits decoded xyxy boxes.
    float x1 = tensor_value(boxes, box_layout, anchor, 0);
    float y1 = tensor_value(boxes, box_layout, anchor, 1);
    float x2 = tensor_value(boxes, box_layout, anchor, 2);
    float y2 = tensor_value(boxes, box_layout, anchor, 3);
    x1 = (x1 - transform.pad_x) / transform.scale;
    y1 = (y1 - transform.pad_y) / transform.scale;
    x2 = (x2 - transform.pad_x) / transform.scale;
    y2 = (y2 - transform.pad_y) / transform.scale;
    x1 = std::clamp(x1, 0.0F, static_cast<float>(transform.source_width - 1));
    y1 = std::clamp(y1, 0.0F, static_cast<float>(transform.source_height - 1));
    x2 = std::clamp(x2, 0.0F, static_cast<float>(transform.source_width - 1));
    y2 = std::clamp(y2, 0.0F, static_cast<float>(transform.source_height - 1));
    if (x2 > x1 && y2 > y1) detections.push_back({x1, y1, x2, y2, best_score, best_class});
  }
  std::sort(detections.begin(), detections.end(),
            [](const Detection& left, const Detection& right) {
              return left.confidence > right.confidence;
            });
  if (detections.size() > 300) detections.resize(300);
  return detections;
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

double mean(const std::vector<double>& values) {
  return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(std::ceil(fraction * values.size()) - 1.0);
  return values.at(std::min(index, values.size() - 1));
}

class RknnModel {
 public:
  explicit RknnModel(const std::string& path) : bytes_(read_file(path)) {
    check_rknn(rknn_init(&context_, bytes_.data(), static_cast<std::uint32_t>(bytes_.size()), 0, nullptr),
               "rknn_init");
    const int mask_status = rknn_set_core_mask(context_, RKNN_NPU_CORE_ALL);
    if (mask_status < 0) {
      std::cerr << "[FIREFLY_BENCH][RKNN][WARN] rknn_set_core_mask failed: "
                << mask_status << '\n';
    }
    rknn_input_output_num count{};
    check_rknn(rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)),
               "query input/output count");
    if (count.n_input != 1 || count.n_output < 2) {
      throw std::runtime_error("expected one input and at least two outputs");
    }
    input_attr_.index = 0;
    check_rknn(rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_)),
               "query input attributes");
    output_attrs_.resize(count.n_output);
    for (std::uint32_t i = 0; i < count.n_output; ++i) {
      output_attrs_[i].index = i;
      check_rknn(rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i],
                            sizeof(output_attrs_[i])), "query output attributes");
    }
    score_layout_ = locate_tensor(output_attrs_, 3);
    box_layout_ = locate_tensor(output_attrs_, 4);
  }

  ~RknnModel() {
    if (context_ != 0) rknn_destroy(context_);
  }

  RknnModel(const RknnModel&) = delete;
  RknnModel& operator=(const RknnModel&) = delete;

  std::pair<int, int> dimensions() const { return input_size(input_attr_); }
  const rknn_tensor_attr& input_attr() const { return input_attr_; }
  const std::vector<rknn_tensor_attr>& output_attrs() const { return output_attrs_; }

  RunResult run(const cv::Mat& source, float threshold, int target_class) {
    const auto [width, height] = dimensions();
    const auto t0 = Clock::now();
    Letterbox prepared = letterbox(source, width, height);
    const auto t1 = Clock::now();

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = static_cast<std::uint32_t>(prepared.rgb.total() * prepared.rgb.elemSize());
    input.buf = prepared.rgb.data;
    input.pass_through = 0;
    check_rknn(rknn_inputs_set(context_, 1, &input), "rknn_inputs_set");
    check_rknn(rknn_run(context_, nullptr), "rknn_run");
    std::vector<rknn_output> outputs(output_attrs_.size());
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      outputs[i].index = static_cast<std::uint32_t>(i);
      outputs[i].want_float = 1;
    }
    check_rknn(rknn_outputs_get(context_, static_cast<std::uint32_t>(outputs.size()),
                                outputs.data(), nullptr), "rknn_outputs_get");
    const auto t2 = Clock::now();
    std::vector<Detection> detections;
    try {
      detections = postprocess(outputs, score_layout_, box_layout_, prepared,
                               threshold, target_class);
    } catch (...) {
      rknn_outputs_release(context_, static_cast<std::uint32_t>(outputs.size()), outputs.data());
      throw;
    }
    check_rknn(rknn_outputs_release(context_, static_cast<std::uint32_t>(outputs.size()),
                                    outputs.data()), "rknn_outputs_release");
    const auto t3 = Clock::now();
    return {elapsed_ms(t0, t1), elapsed_ms(t1, t2), elapsed_ms(t2, t3),
            std::move(detections)};
  }

 private:
  std::vector<std::uint8_t> bytes_;
  rknn_context context_ = 0;
  rknn_tensor_attr input_attr_{};
  std::vector<rknn_tensor_attr> output_attrs_;
  TensorLayout score_layout_;
  TensorLayout box_layout_;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    cv::Mat image = cv::imread(options.image, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("cannot decode image: " + options.image);
    RknnModel model(options.model);
    const auto [width, height] = model.dimensions();
    std::cerr << "[FIREFLY_BENCH][MODEL] input=" << width << 'x' << height
              << " input_tensor=" << dims_string(model.input_attr()) << '\n';
    for (const auto& attr : model.output_attrs()) {
      std::cerr << "[FIREFLY_BENCH][MODEL] output[" << attr.index
                << "]=" << dims_string(attr) << '\n';
    }
    for (int i = 0; i < options.warmup; ++i) {
      static_cast<void>(model.run(image, options.threshold, options.target_class));
    }

    std::vector<double> preprocessing;
    std::vector<double> inference;
    std::vector<double> postprocessing;
    std::vector<double> total;
    RunResult final_result;
    preprocessing.reserve(options.runs);
    inference.reserve(options.runs);
    postprocessing.reserve(options.runs);
    total.reserve(options.runs);
    for (int i = 0; i < options.runs; ++i) {
      final_result = model.run(image, options.threshold, options.target_class);
      preprocessing.push_back(final_result.preprocess_ms);
      inference.push_back(final_result.inference_ms);
      postprocessing.push_back(final_result.postprocess_ms);
      total.push_back(final_result.preprocess_ms + final_result.inference_ms +
                      final_result.postprocess_ms);
    }
    const float best = final_result.detections.empty()
                           ? 0.0F
                           : final_result.detections.front().confidence;
    const double mean_total = mean(total);
    std::cout << std::fixed << std::setprecision(3)
              << "{\n"
              << "  \"component\": \"firefly_rknn_benchmark\",\n"
              << "  \"input_size\": [" << width << ", " << height << "],\n"
              << "  \"precision\": \"INT8\",\n"
              << "  \"runs\": " << options.runs << ",\n"
              << "  \"preprocess_mean_ms\": " << mean(preprocessing) << ",\n"
              << "  \"inference_mean_ms\": " << mean(inference) << ",\n"
              << "  \"postprocess_mean_ms\": " << mean(postprocessing) << ",\n"
              << "  \"frame_to_result_mean_ms\": " << mean_total << ",\n"
              << "  \"frame_to_result_p95_ms\": " << percentile(total, 0.95) << ",\n"
              << "  \"throughput_fps\": " << (1000.0 / mean_total) << ",\n"
              << "  \"target_detections_last_run\": " << final_result.detections.size() << ",\n"
              << "  \"best_target_confidence_last_run\": " << best << "\n"
              << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FIREFLY_BENCH][FATAL][ERROR] " << error.what() << '\n';
    return 1;
  }
}
