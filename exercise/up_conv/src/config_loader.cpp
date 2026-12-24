/**
 * @file config_loader.cpp
 * @brief 上卷积练习配置的 JSON 加载与校验实现
 *
 * @details
 * 使用 nlohmann/json 解析 config/config.json：
 *  - 读取顶层 "input"、"output"；
 *  - 读取顶层 "kernel"：对象，键为核名（归一化为小写），值为核定义：
 *    纯数组（层 -> 行 -> 元素，stride=1）或对象
 *    {"stride": N, "layers": [...]}（N 为铺开步幅，>=1，缺省 1），
 *    校验各层为规则矩形矩阵且尺寸一致；
 *  - 读取顶层 "flows"：对象，键为文件名精确名/通配符模式/"default"，
 *    值为一套流程（外层数组 = 串行阶段，内层数组 = 该阶段的并行算子），
 *    算子名统一归一化为小写，且必须已在 "kernel" 中定义。
 * 解析完成后对全部参数进行合理性校验，非法时抛出异常并给出原因。
 */

#include "up_conv/config_loader.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace up_conv {

namespace {
namespace fs = std::filesystem;

/// 保留键：通配符与精确名均未命中时使用的默认流程。
constexpr std::string_view kDefaultKey = "default";

/**
 * @brief 将字符串转为小写
 *
 * 核名/算子名大小写不敏感，加载时统一归一化为小写。
 */
std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

/**
 * @brief 解析并校验一个多层 2D 上卷积核
 *
 * 层 -> 行 -> 元素三层嵌套数组；各层必须为非空规则矩形矩阵，
 * 且所有层尺寸一致（层数在运行时须与输入图像通道数一致）。
 *
 * @param layers_json 多层核 JSON（层 -> 行 -> 元素）
 * @param name        核名（报错时标注）
 * @return 解析后的多层核
 *
 * @exception std::runtime_error 结构非法时抛出
 */
std::vector<std::vector<std::vector<double>>> ParseKernelLayers(
    const nlohmann::json& layers_json, const std::string& name) {
  if (!layers_json.is_array() || layers_json.empty()) {
    throw std::runtime_error("配置错误: kernel['" + name +
                             "'] 的 layers 必须为非空数组（层 -> 行 -> 元素）");
  }

  std::vector<std::vector<std::vector<double>>> layers;
  for (const auto& layer_json : layers_json) {
    if (!layer_json.is_array() || layer_json.empty()) {
      throw std::runtime_error("配置错误: kernel['" + name +
                               "'] 的每层必须为非空数组（行 -> 元素）");
    }
    std::vector<std::vector<double>> layer;
    for (const auto& row_json : layer_json) {
      if (!row_json.is_array() || row_json.empty()) {
        throw std::runtime_error("配置错误: kernel['" + name +
                                 "'] 的每行必须为非空数值数组");
      }
      std::vector<double> row;
      for (const auto& val : row_json) {
        if (!val.is_number()) {
          throw std::runtime_error("配置错误: kernel['" + name +
                                   "'] 含非数值元素");
        }
        row.push_back(val.get<double>());
      }
      layer.push_back(std::move(row));
    }
    // 各行等长（规则矩形矩阵）。
    const size_t cols = layer.front().size();
    for (const auto& row : layer) {
      if (row.size() != cols) {
        throw std::runtime_error("配置错误: kernel['" + name +
                                 "'] 每行元素数必须一致（规则矩形矩阵）");
      }
    }
    layers.push_back(std::move(layer));
  }

  // 各层尺寸一致。
  const size_t rows = layers.front().size();
  const size_t cols = layers.front().front().size();
  for (const auto& layer : layers) {
    if (layer.size() != rows || layer.front().size() != cols) {
      throw std::runtime_error("配置错误: kernel['" + name +
                               "'] 各层核尺寸必须一致");
    }
  }
  return layers;
}

/**
 * @brief 解析并校验一个上卷积核定义（纯数组或 {"stride","layers"} 对象）
 *
 * 纯数组形式等价于 stride=1；对象形式须含 "layers"，可选 "stride"
 * （整数 >=1，缺省 1），不允许其他键。
 *
 * @param kernel_json 核 JSON
 * @param name        核名（报错时标注）
 * @return 解析后的核（stride + 多层 2D 核）
 *
 * @exception std::runtime_error 结构非法时抛出
 */
Kernel ParseKernel(const nlohmann::json& kernel_json, const std::string& name) {
  Kernel kernel;
  if (kernel_json.is_array()) {
    // 旧式纯数组：stride=1。
    kernel.layers = ParseKernelLayers(kernel_json, name);
    return kernel;
  }
  if (!kernel_json.is_object()) {
    throw std::runtime_error("配置错误: kernel['" + name +
                             "'] 必须为数组（层 -> 行 -> 元素）或对象 "
                             "{\"stride\": N, \"layers\": [...]}");
  }
  for (auto it = kernel_json.begin(); it != kernel_json.end(); ++it) {
    if (it.key() != "stride" && it.key() != "layers") {
      throw std::runtime_error("配置错误: kernel['" + name +
                               "'] 含未知键 '" + it.key() +
                               "'，仅支持 \"stride\" 与 \"layers\"");
    }
  }
  if (!kernel_json.contains("layers")) {
    throw std::runtime_error("配置错误: kernel['" + name +
                             "'] 缺少 \"layers\"（多层 2D 核）");
  }
  kernel.layers = ParseKernelLayers(kernel_json.at("layers"), name);
  if (kernel_json.contains("stride")) {
    const nlohmann::json& stride_json = kernel_json.at("stride");
    if (!stride_json.is_number_integer() || stride_json.get<int>() < 1) {
      throw std::runtime_error("配置错误: kernel['" + name +
                               "'] 的 \"stride\" 必须为 >=1 的整数");
    }
    kernel.stride = stride_json.get<int>();
  }
  return kernel;
}

/**
 * @brief 解析并校验 "kernel" 节点
 *
 * @param kernels_json "kernel" 对象（键 = 核名，值 = 多层核）
 * @return 核名（小写）-> 多层核 的映射
 *
 * @exception std::runtime_error 结构非法或核名为空时抛出
 */
std::map<std::string, Kernel> ParseKernels(const nlohmann::json& kernels_json) {
  if (!kernels_json.is_object()) {
    throw std::runtime_error("配置错误: \"kernel\" 必须为对象（键 = 核名, 值 = 多层核）");
  }
  if (kernels_json.empty()) {
    throw std::runtime_error("配置错误: \"kernel\" 不能为空");
  }
  std::map<std::string, Kernel> kernels;
  for (auto it = kernels_json.begin(); it != kernels_json.end(); ++it) {
    const std::string name = ToLower(it.key());
    if (name.empty()) {
      throw std::runtime_error("配置错误: \"kernel\" 含空核名");
    }
    kernels[name] = ParseKernel(it.value(), it.key());
  }
  return kernels;
}

/**
 * @brief 解析并校验一套流程（"flows" 的值）
 *
 * @param flow_json 流程 JSON（数组：阶段 -> 并行核名）
 * @param where     报错时标注的位置（如 "flows[1.jpg]"）
 * @param kernels   已解析的核集合（算子名必须在其中定义）
 * @return 归一化（核名小写）后的流程
 *
 * @exception std::runtime_error 结构非法或核名未定义时抛出
 */
Flow ParseFlowStages(const nlohmann::json& flow_json,
                     const std::string& where,
                     const std::map<std::string, Kernel>& kernels) {
  if (!flow_json.is_array()) {
    throw std::runtime_error("配置错误: " + where + " 必须为数组");
  }
  Flow flow;
  for (const auto& stage : flow_json) {
    if (!stage.is_array()) {
      throw std::runtime_error("配置错误: " + where +
                               " 内层元素必须为数组（并行算子）");
    }
    std::vector<std::string> ops;
    for (const auto& op : stage) {
      const std::string name = ToLower(op.get<std::string>());
      if (kernels.find(name) == kernels.end()) {
        throw std::runtime_error(
            "配置错误: " + where + " 含未定义的核名 '" + name +
            "'，须先在 \"kernel\" 节点中定义");
      }
      ops.push_back(name);
    }
    if (ops.empty()) {
      throw std::runtime_error("配置错误: " + where +
                               " 存在空的并行算子数组");
    }
    flow.push_back(std::move(ops));
  }
  if (flow.empty()) {
    throw std::runtime_error("配置错误: " + where + " 流程不能为空");
  }
  return flow;
}

/**
 * @brief 校验 flows 的键是否合法
 *
 * 键须为文件名/通配符模式，不允许包含路径分隔符。
 *
 * @exception std::runtime_error 键为空或包含路径分隔符时抛出
 */
void ValidateFlowKey(const std::string& key) {
  if (key.empty()) {
    throw std::runtime_error("配置错误: \"flows\" 含空键");
  }
  if (key.find('/') != std::string::npos ||
      key.find('\\') != std::string::npos) {
    throw std::runtime_error("配置错误: \"flows\" 键 '" + key +
                             "' 不允许包含路径分隔符（仅匹配文件名）");
  }
}

/**
 * @brief 通配符匹配（仅支持 "*" 任意串与 "?" 单字符）
 *
 * @param pattern 匹配模式（flows 的键）
 * @param text    待匹配的图像文件名
 * @return 命中返回 true
 */
bool GlobMatch(std::string_view pattern, std::string_view text) {
  size_t p = 0, t = 0;
  size_t star_pos = std::string_view::npos;  // 最近一次 "*" 的位置
  size_t star_mark = 0;                      // "*" 已吞并到的文本位置
  while (t < text.size()) {
    if (p < pattern.size() &&
        (pattern[p] == '?' || pattern[p] == text[t])) {
      ++p;
      ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star_pos = p++;
      star_mark = t;
    } else if (star_pos != std::string_view::npos) {
      // 回溯：让上一个 "*" 多吞并一个字符。
      p = star_pos + 1;
      t = ++star_mark;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

}  // namespace

UpConvConfig LoadConfig(const std::string& config_path) {
  std::ifstream file(config_path);
  if (!file.is_open()) {
    throw std::runtime_error("无法打开配置文件: " + config_path);
  }

  nlohmann::json root;
  try {
    file >> root;
  } catch (const nlohmann::json::parse_error& e) {
    throw std::runtime_error("配置文件 JSON 解析失败 (" + config_path + "): " + e.what());
  }

  UpConvConfig config;

  // 顶层：输入目录与输出目录。
  config.input_dir = root.at("input").get<std::string>();
  config.output_dir = root.at("output").get<std::string>();

  // 顶层：上卷积核集合（flows 中的算子名引用这里的核名）。
  config.kernels = ParseKernels(root.at("kernel"));

  // 顶层：按文件名区分的多套处理流程。
  const nlohmann::json& flows = root.at("flows");
  if (!flows.is_object()) {
    throw std::runtime_error("配置错误: \"flows\" 必须为对象（键 = 文件名匹配规则, 值 = 流程）");
  }
  if (flows.empty()) {
    throw std::runtime_error("配置错误: \"flows\" 不能为空");
  }
  for (auto it = flows.begin(); it != flows.end(); ++it) {
    ValidateFlowKey(it.key());
    config.flows[it.key()] =
        ParseFlowStages(it.value(), "flows[" + it.key() + "]", config.kernels);
  }

  // ---- 参数校验 ----
  if (config.input_dir.empty()) {
    throw std::runtime_error("配置错误: \"input\" 输入目录不能为空");
  }
  if (!fs::is_directory(config.input_dir)) {
    throw std::runtime_error("配置错误: \"input\" 目录不存在: " + config.input_dir);
  }
  if (config.output_dir.empty()) {
    throw std::runtime_error("配置错误: \"output\" 输出目录不能为空");
  }
  if (config.flows.empty()) {
    throw std::runtime_error("配置错误: 图像处理流程不能为空");
  }

  return config;
}

const Flow* SelectFlow(const UpConvConfig& config, const std::string& filename,
                       std::string* matched_key) {
  // 1. 精确文件名优先。
  auto exact = config.flows.find(filename);
  if (exact != config.flows.end()) {
    if (matched_key != nullptr) {
      *matched_key = exact->first;
    }
    return &exact->second;
  }
  // 2. 通配符模式：std::map 按键名字典序，命中第一个即返回（确定性匹配）。
  for (const auto& [key, flow] : config.flows) {
    if (key == kDefaultKey) {
      continue;
    }
    if (GlobMatch(key, filename)) {
      if (matched_key != nullptr) {
        *matched_key = key;
      }
      return &flow;
    }
  }
  // 3. 兜底 "default"。
  auto fallback = config.flows.find(std::string(kDefaultKey));
  if (fallback != config.flows.end()) {
    if (matched_key != nullptr) {
      *matched_key = fallback->first;
    }
    return &fallback->second;
  }
  return nullptr;
}

}  // namespace up_conv
