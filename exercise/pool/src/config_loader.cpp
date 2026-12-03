/**
 * @file config_loader.cpp
 * @brief 池化练习配置的 JSON 加载与校验实现
 *
 * @details
 * 使用 nlohmann/json 解析 config/config.json：
 *  - 读取顶层 "input"、"output"，可选 "seed"（随机池化种子）；
 *  - 读取顶层 "flows"：对象，键为文件名精确名/通配符模式/"default"，
 *    值为一套流程（外层数组 = 串行阶段，内层数组 = 该阶段的并行算子），
 *    算子名统一归一化为小写；兼容旧版顶层 "flow"（等价于 "default"）；
 *  - 校验算子名属于内置算子集合（maxN / avgN / gap / randN / l2N /
 *    medianN）。
 * 解析完成后对全部参数进行合理性校验，非法时抛出异常并给出原因。
 */

#include "pool/config_loader.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace pool {

namespace {
namespace fs = std::filesystem;

/// 保留键：通配符与精确名均未命中时使用的默认流程。
constexpr std::string_view kDefaultKey = "default";

/// 带窗口参数的池化方法前缀（后接窗口边长数字 N >= 2）。
const char* const kWindowPrefixes[] = {"max", "avg", "rand", "l2", "median"};

/**
 * @brief 校验窗口边长数字串（非空、全数字且 >= 2）
 *
 * @param digits 算子名去除方法前缀后的数字部分
 * @return 合法返回 true
 */
bool IsValidWindowDigits(const std::string& digits) {
  if (digits.empty() ||
      !std::all_of(digits.begin(), digits.end(),
                   [](unsigned char c) { return std::isdigit(c) != 0; })) {
    return false;
  }
  try {
    return std::stol(digits) >= 2;
  } catch (const std::exception&) {  // 超出 long 范围
    return false;
  }
}

/**
 * @brief 是否支持该算子名（小写）
 *
 * 支持卷积前置算子 sobel / laplacian / s1x / s1y / d1x / d1y（先卷积
 * 后池化），池化算子 maxN / avgN / randN / l2N / medianN（N 为池化
 * 窗口边长，N >= 2）与 gap（全局平均池化，无窗口参数）。
 */
bool IsSupportedOp(const std::string& name) {
  if (name == "sobel" || name == "laplacian" || name == "s1x" ||
      name == "s1y" || name == "d1x" || name == "d1y") {
    return true;
  }
  if (name == "gap") {
    return true;
  }
  for (const char* prefix : kWindowPrefixes) {
    if (name.rfind(prefix, 0) == 0) {
      return IsValidWindowDigits(
          name.substr(std::strlen(prefix)));
    }
  }
  return false;
}

/**
 * @brief 将字符串转为小写
 *
 * 算子名大小写不敏感，加载时统一归一化为小写以匹配内置算子集合。
 */
std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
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

/**
 * @brief 解析并校验一套流程（"flows" 的值或旧版顶层 "flow"）
 *
 * @param flow_json 流程 JSON（数组：阶段 -> 并行算子名）
 * @param where     报错时标注的位置（如 "flows[0.jpg]"）
 * @return 归一化（算子名小写）后的流程
 *
 * @exception std::runtime_error 结构非法或算子名未知时抛出
 */
Flow ParseFlowStages(const nlohmann::json& flow_json,
                     const std::string& where) {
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
      if (!IsSupportedOp(name)) {
        throw std::runtime_error(
            "配置错误: " + where + " 含未知算子 '" + name +
            "'，支持: 卷积前置 sobel / laplacian / s1x / s1y / d1x / d1y，"
            "池化 maxN / avgN / gap / randN / l2N / medianN "
            "(N 为池化窗口边长, N>=2)");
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

}  // namespace

PoolConfig LoadConfig(const std::string& config_path) {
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

  PoolConfig config;

  // 顶层：输入目录与输出目录。
  config.input_dir = root.at("input").get<std::string>();
  config.output_dir = root.at("output").get<std::string>();

  // 顶层：随机池化（randN）随机数种子（可选，默认 0）。
  if (root.contains("seed")) {
    const nlohmann::json& seed_json = root.at("seed");
    if (!seed_json.is_number_unsigned()) {
      throw std::runtime_error("配置错误: \"seed\" 须为非负整数");
    }
    config.seed = seed_json.get<uint64_t>();
  }

  // 顶层：按文件名区分的多套处理流程；兼容旧版顶层 "flow"。
  if (root.contains("flows")) {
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
          ParseFlowStages(it.value(), "flows[" + it.key() + "]");
    }
  } else if (root.contains("flow")) {
    // 旧版配置：全局单套流程，等价于仅含 "default"。
    config.flows[std::string(kDefaultKey)] =
        ParseFlowStages(root.at("flow"), "\"flow\"");
  } else {
    throw std::runtime_error("配置错误: 缺少 \"flows\"（或旧版 \"flow\"）");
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

const Flow* SelectFlow(const PoolConfig& config, const std::string& filename,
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

}  // namespace pool
