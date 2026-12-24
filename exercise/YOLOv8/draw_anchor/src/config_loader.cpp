/**
 * @file config_loader.cpp
 * @brief draw_anchor 功能配置的 JSON 加载与校验实现
 *
 * @details
 * 使用 nlohmann/json 解析 config/config.json：
 *  - 读取顶层 "output"、"image_size"；
 *  - 读取顶层 "layers"：检测头网格层数组，每层含 "grid"、"stride"、
 *    "color"（OpenCV BGR 三元素数组）、"marker"（pixel / cross，可选）、
 *    "arm"（十字星臂长半径，可选），锚点自浅层至深层依次绘制。
 * 解析完成后对全部参数进行合理性校验，非法时抛出异常并给出原因。
 */

#include "draw_anchor/config_loader.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace draw_anchor {

namespace {

/**
 * @brief 解析并校验一个检测头网格层
 *
 * @param layer_json 层 JSON（对象：grid / stride / color / marker / arm）
 * @param index      层序号（报错时标注位置）
 * @param image_size 原图边长（校验 grid * stride == image_size）
 * @return 解析后的 AnchorLayer
 *
 * @exception std::runtime_error 结构非法或参数不合理时抛出
 */
AnchorLayer ParseLayer(const nlohmann::json& layer_json, size_t index,
                       int image_size) {
  const std::string where = "layers[" + std::to_string(index) + "]";
  if (!layer_json.is_object()) {
    throw std::runtime_error("配置错误: " + where + " 必须为对象");
  }

  AnchorLayer layer;
  layer.grid = layer_json.at("grid").get<int>();
  layer.stride = layer_json.at("stride").get<int>();

  // 颜色：OpenCV BGR 三元素数组（第 k 元素对应第 k 通道）。
  const nlohmann::json& color = layer_json.at("color");
  if (!color.is_array() || color.size() != 3) {
    throw std::runtime_error("配置错误: " + where +
                             " \"color\" 必须为 BGR 三元素数组");
  }
  for (const auto& channel : color) {
    const int value = channel.get<int>();
    if (value < 0 || value > 255) {
      throw std::runtime_error("配置错误: " + where +
                               " \"color\" 分量需在 [0, 255] 内");
    }
  }
  layer.color = cv::Scalar(color[0].get<int>(), color[1].get<int>(),
                           color[2].get<int>());

  // 标记形状（可选）："pixel"（默认）或 "cross"（十字星）。
  if (layer_json.contains("marker")) {
    const std::string marker = layer_json.at("marker").get<std::string>();
    if (marker == "pixel") {
      layer.marker = Marker::kPixel;
    } else if (marker == "cross") {
      layer.marker = Marker::kCross;
    } else {
      throw std::runtime_error("配置错误: " + where +
                               " \"marker\" 仅支持 \"pixel\" / \"cross\"");
    }
  }

  // 十字星臂长半径（可选）：默认 stride / 4，仅十字星时生效。
  if (layer_json.contains("arm")) {
    layer.arm = layer_json.at("arm").get<int>();
  } else if (layer.marker == Marker::kCross) {
    layer.arm = std::max(1, layer.stride / 4);
  }

  if (layer.grid <= 0) {
    throw std::runtime_error("配置错误: " + where + " \"grid\" 需 > 0");
  }
  if (layer.stride <= 0) {
    throw std::runtime_error("配置错误: " + where + " \"stride\" 需 > 0");
  }
  if (layer.marker == Marker::kCross && layer.arm < 1) {
    throw std::runtime_error("配置错误: " + where + " \"arm\" 需 >= 1");
  }
  if (layer.marker == Marker::kCross && layer.arm * 2 + 1 > layer.stride) {
    throw std::runtime_error("配置错误: " + where + " \"arm\"(" +
                             std::to_string(layer.arm) +
                             ") 过大，相邻锚点十字星会重叠（需 2*arm+1 <= stride）");
  }
  if (layer.grid * layer.stride != image_size) {
    throw std::runtime_error(
        "配置错误: " + where + " grid(" + std::to_string(layer.grid) +
        ") * stride(" + std::to_string(layer.stride) + ") != image_size(" +
        std::to_string(image_size) + ")，锚点无法完整映射到原图");
  }
  return layer;
}

}  // namespace

DrawAnchorConfig LoadConfig(const std::string& config_path) {
  std::ifstream file(config_path);
  if (!file.is_open()) {
    throw std::runtime_error("无法打开配置文件: " + config_path);
  }

  nlohmann::json root;
  try {
    file >> root;
  } catch (const nlohmann::json::parse_error& e) {
    throw std::runtime_error("配置文件 JSON 解析失败 (" + config_path +
                             "): " + e.what());
  }

  DrawAnchorConfig config;

  // 顶层：输出目录与原图（网络输入）边长。
  config.output_dir = root.at("output").get<std::string>();
  config.image_size = root.at("image_size").get<int>();

  // 顶层：检测头网格层数组。
  const nlohmann::json& layers = root.at("layers");
  if (!layers.is_array() || layers.empty()) {
    throw std::runtime_error("配置错误: \"layers\" 必须为非空数组");
  }
  for (size_t i = 0; i < layers.size(); ++i) {
    config.layers.push_back(ParseLayer(layers[i], i, config.image_size));
  }

  // ---- 参数校验 ----
  if (config.output_dir.empty()) {
    throw std::runtime_error("配置错误: \"output\" 输出目录不能为空");
  }
  if (config.image_size <= 0) {
    throw std::runtime_error("配置错误: \"image_size\" 需 > 0");
  }

  return config;
}

}  // namespace draw_anchor
