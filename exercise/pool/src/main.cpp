/**
 * @file main.cpp
 * @brief 池化练习程序入口
 *
 * @details
 * 程序启动流程：
 *  1. 解析命令行参数（--config 指定配置文件）；
 *  2. 加载并校验池化配置（input / output / seed / flows）；
 *  3. 扫描输入目录下的图像文件；
 *  4. 对每张图像按其匹配的 "flows" 流程执行卷积/池化处理：键为精确
 *     文件名/通配符模式/"default"，值为串行阶段（内层为并行算子，
 *     卷积算子仅作池化前置）；
 *  5. 结果图像写入输出目录（文件名带算子路径后缀，如 1_max2.png）；
 *  6. 将该图像的全部结果拼接为一张对比大图（单元格取全部结果图的
 *     最大高度与最大宽度，每张结果图最近邻插值缩放到单元格尺寸且
 *     不修改像素值，最近邻插值放大 2 倍且不修改像素值，文件名
 *     按行标注各格方法）写入输出目录，
 *     如 1_combine_r1-max2-avg2-rand2_r2-l22-median2.png。
 *
 * 用法示例：
 *  ./pool
 *  ./pool --config /path/config.json
 *  ./pool --help
 *
 * @note 默认配置文件路径 "config/config.json" 相对于运行目录，
 *       建议在 exercise/pool 目录下运行。
 *
 * @author bg11738
 * @version 1.0.0
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <spdlog/spdlog.h>

#include "pool/config_loader.h"
#include "pool/pool_processor.h"

namespace {
namespace fs = std::filesystem;

/// 命令行参数集合。
struct ProgramArgs {
  std::string config_path = "config/config.json";  ///< 配置文件路径
};

/// 支持的图像扩展名（小写）。
const std::vector<std::string> kImageExts = {".jpg", ".jpeg", ".png", ".bmp"};

/**
 * @brief 将字符串转为小写
 */
std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

/**
 * @brief 解析命令行参数
 *
 * @param argc 参数个数
 * @param argv 参数数组
 * @return 解析得到的 ProgramArgs
 *
 * @note 支持 --config/-c <path>、--config=<path>、--help/-h；
 *       未知参数忽略并告警。
 */
ProgramArgs ParseArgs(int argc, char* argv[]) {
  ProgramArgs args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" || arg == "-c") {
      if (i + 1 < argc) {
        args.config_path = argv[++i];
      }
    } else if (arg.rfind("--config=", 0) == 0) {
      args.config_path = arg.substr(std::string("--config=").size());
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "用法: pool [选项]\n"
                << "选项:\n"
                << "  -c, --config <path>  指定 config.json 路径\n"
                << "                        (默认: config/config.json)\n"
                << "  -h, --help           显示帮助信息\n";
      std::exit(EXIT_SUCCESS);
    } else {
      std::cerr << "警告: 忽略未知参数: " << arg << "\n";
    }
  }
  return args;
}

/**
 * @brief 扫描目录下的图像文件
 *
 * @param dir 输入目录路径
 * @return 图像文件完整路径列表（按文件名排序）
 */
std::vector<std::string> ListInputImages(const std::string& dir) {
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string ext = ToLower(entry.path().extension().string());
    if (std::find(kImageExts.begin(), kImageExts.end(), ext) !=
        kImageExts.end()) {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace

int main(int argc, char* argv[]) {
  const ProgramArgs args = ParseArgs(argc, argv);

  spdlog::info("加载配置: {}", args.config_path);

  try {
    const pool::PoolConfig config = pool::LoadConfig(args.config_path);
    spdlog::info("输入目录: {}", config.input_dir);
    spdlog::info("输出目录: {}", config.output_dir);
    spdlog::info("随机池化种子: {}", config.seed);

    // 打印各套处理流程（键 -> 串行阶段 -> 并行算子）。
    for (const auto& [key, flow] : config.flows) {
      std::string stages_text;
      for (size_t i = 0; i < flow.size(); ++i) {
        if (i > 0) {
          stages_text += " -> ";
        }
        std::string ops_text;
        for (size_t j = 0; j < flow[i].size(); ++j) {
          if (j > 0) {
            ops_text += ", ";
          }
          ops_text += flow[i][j];
        }
        stages_text += "[" + ops_text + "]";
      }
      spdlog::info("流程 [{}]: {} (阶段内并行)", key, stages_text);
    }

    fs::create_directories(config.output_dir);

    const std::vector<std::string> files = ListInputImages(config.input_dir);
    if (files.empty()) {
      spdlog::warn("输入目录 {} 中未找到图像文件", config.input_dir);
    }

    const auto start = std::chrono::steady_clock::now();
    size_t result_count = 0;

    for (const auto& file : files) {
      cv::Mat image = cv::imread(file, cv::IMREAD_COLOR);
      if (image.empty()) {
        spdlog::warn("读取图像失败: {}", file);
        continue;
      }
      spdlog::info("---- 处理: {} ({:d}x{:d}) ----", file, image.cols,
                   image.rows);

      // 按文件名选择该图像的处理流程（精确名 > 通配符 > default）。
      const std::string filename = fs::path(file).filename().string();
      std::string flow_key;
      const pool::Flow* flow =
          pool::SelectFlow(config, filename, &flow_key);
      if (flow == nullptr) {
        spdlog::warn("图像 {} 无匹配处理流程（且无 default），跳过", filename);
        continue;
      }
      spdlog::info("匹配流程: [{}]", flow_key);

      const std::string base_name = fs::path(file).stem().string();
      const auto results = pool::RunFlow(image, *flow, config.seed);
      for (const auto& result : results) {
        const std::string filename =
            pool::SaveResult(result, base_name, config.output_dir);
        spdlog::info("输出: {}/{}", config.output_dir, filename);
        ++result_count;
      }

      // 全部结果拼接为一张对比大图（单元格取最大高/宽）。
      const std::string combined =
          pool::SaveCombinedResult(results, base_name, config.output_dir);
      if (!combined.empty()) {
        spdlog::info("输出拼接图: {}/{}", config.output_dir, combined);
      }
    }

    const double elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    spdlog::info("==== 池化处理完成: {} 张图像, {} 张结果图, 耗时 {:.3f} 秒 ====",
                 files.size(), result_count, elapsed_seconds);
  } catch (const std::exception& e) {
    spdlog::error("错误: {}", e.what());
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
