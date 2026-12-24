/**
 * @file main.cpp
 * @brief draw_anchor 功能程序入口（YOLOv8 锚点图绘制）
 *
 * @details
 * 程序启动流程：
 *  1. 解析命令行参数（--config 指定配置文件）；
 *  2. 加载并校验锚点图配置（output / image_size / layers）；
 *  3. 绘制合并锚点图：三尺度检测头锚点完整映射在原图 640x640 尺寸上，
 *     80x80 用红色像素、40x40 / 20x20 用十字星（绿色 / 蓝色）；
 *  4. 逐层绘制分层锚点图（每层一张 640x640，仅含该层锚点）；
 *  5. 将各分层锚点图水平拼接为一张长图；
 *  6. 结果图像写入输出目录：合并图 anchor_map_640.png、分层图
 *     anchor_map_640_g<网格>.png、拼接图 anchor_map_640_g..._concat.png。
 *
 * 用法示例：
 *  ./draw_anchor
 *  ./draw_anchor --config /path/config.json
 *  ./draw_anchor --help
 *
 * @note 默认配置文件路径 "config/config.json" 相对于运行目录，
 *       建议在 exercise/YOLOv8/draw_anchor 目录下运行
 *       （./draw_anchor/scripts/run.sh 已自动切换）。
 *
 * @author bg11738
 * @version 1.0.0
 */

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <spdlog/spdlog.h>

#include "draw_anchor/anchor_drawer.h"
#include "draw_anchor/config_loader.h"

namespace {

/// 命令行参数集合。
struct ProgramArgs {
  std::string config_path = "config/config.json";  ///< 配置文件路径
};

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
      std::cout << "用法: draw_anchor [选项]\n"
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

}  // namespace

int main(int argc, char* argv[]) {
  const ProgramArgs args = ParseArgs(argc, argv);

  spdlog::info("加载配置: {}", args.config_path);

  try {
    const draw_anchor::DrawAnchorConfig config =
        draw_anchor::LoadConfig(args.config_path);
    spdlog::info("输出目录: {}", config.output_dir);
    spdlog::info("原图（网络输入）边长: {:d}x{:d}", config.image_size,
                 config.image_size);

    // 打印各检测头网格层（网格边长 -> 步长 -> 锚点数 -> 标记形状）。
    size_t anchor_count = 0;
    for (const auto& layer : config.layers) {
      const size_t count =
          static_cast<size_t>(layer.grid) * static_cast<size_t>(layer.grid);
      anchor_count += count;
      spdlog::info("检测头网格: {:d}x{:d} (stride={:d}, 锚点 {:d} 个, {})",
                   layer.grid, layer.grid, layer.stride, count,
                   layer.marker == draw_anchor::Marker::kCross
                       ? "十字星臂长 " + std::to_string(layer.arm)
                       : "像素点");
    }

    const auto start = std::chrono::steady_clock::now();

    // 合并锚点图：全部层绘于同一画布（无后缀）。
    const cv::Mat anchor_map =
        draw_anchor::DrawAnchorMap(config.image_size, config.layers);
    const std::string merged_file = draw_anchor::SaveAnchorMap(
        anchor_map, config.image_size, config.output_dir);
    spdlog::info("输出: {}/{} (全部层合并)", config.output_dir, merged_file);

    // 分层锚点图：每层一张，仅含该层锚点（后缀 _g<网格边长>）。
    std::vector<cv::Mat> layer_maps;
    std::string concat_suffix;
    for (const auto& layer : config.layers) {
      const cv::Mat layer_map =
          draw_anchor::DrawLayerMap(config.image_size, layer);
      const std::string suffix = "_g" + std::to_string(layer.grid);
      const std::string layer_file = draw_anchor::SaveAnchorMap(
          layer_map, config.image_size, config.output_dir, suffix);
      spdlog::info("输出: {}/{} ({}x{} 分层)", config.output_dir, layer_file,
                   layer.grid, layer.grid);
      layer_maps.push_back(layer_map);
      concat_suffix += suffix;
    }

    // 水平拼接图：各分层锚点图按配置顺序拼接（后缀 _concat）。
    const cv::Mat concat_map = draw_anchor::ConcatAnchorMaps(layer_maps);
    const std::string concat_file = draw_anchor::SaveAnchorMap(
        concat_map, config.image_size, config.output_dir,
        concat_suffix + "_concat");
    spdlog::info("输出: {}/{} (水平拼接 {:d}x{:d})", config.output_dir,
                 concat_file, concat_map.cols, concat_map.rows);

    const double elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    spdlog::info(
        "==== 锚点图绘制完成: {:d} 个锚点, {} 张结果图 (合并 1 + 分层 {:d} + "
        "拼接 1), 耗时 {:.3f} 秒 ====",
        anchor_count, layer_maps.size() + 2, layer_maps.size(), elapsed_seconds);
  } catch (const std::exception& e) {
    spdlog::error("错误: {}", e.what());
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
