/**
 * @file anchor_drawer.cpp
 * @brief draw_anchor 功能锚点图绘制实现
 *
 * @details
 * YOLOv8 在三个尺度的特征网格上布点检测：
 *  - P3：stride 8，640x640 输入对应 80x80 网格，6400 个锚点；
 *  - P4：stride 16，对应 40x40 网格，1600 个锚点；
 *  - P5：stride 32，对应 20x20 网格，400 个锚点。
 * 锚点取网格单元 (i, j)（行 i、列 j）的中心，映射回原图坐标为
 * ((j + 0.5) * stride, (i + 0.5) * stride)。绘制时在原图尺寸的白色
 * 画布上把每个锚点画成该层配置颜色的标记：形状由 marker 决定——
 * pixel 为单个像素（80x80 红色），cross 为十字星（40x40 绿色 /
 * 20x20 蓝色，过锚点的横竖两条线段，臂长半径 arm）。各层标记像素
 * 坐标互不重叠（单元中心坐标模 stride 不同），最终得到完整映射在
 * 原图 640x640 尺寸上的彩色锚点图。
 */

#include "draw_anchor/anchor_drawer.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace draw_anchor {

namespace fs = std::filesystem;

namespace {

/**
 * @brief 在画布上绘制一个单像素标记
 */
void DrawPixel(cv::Mat& canvas, int px, int py, const cv::Scalar& color) {
  canvas.at<cv::Vec3b>(py, px) =
      cv::Vec3b(cv::saturate_cast<uchar>(color[0]),
                cv::saturate_cast<uchar>(color[1]),
                cv::saturate_cast<uchar>(color[2]));
}

/**
 * @brief 在画布上绘制一个十字星标记
 *
 * 过锚点 (px, py) 的横竖两条线段：向上下左右各延伸 arm 个像素，
 * 总宽 2 * arm + 1。越界部分裁剪到画布边界内。
 */
void DrawCross(cv::Mat& canvas, int px, int py, int arm,
               const cv::Scalar& color) {
  const cv::Vec3b value(
      cv::saturate_cast<uchar>(color[0]), cv::saturate_cast<uchar>(color[1]),
      cv::saturate_cast<uchar>(color[2]));
  for (int d = -arm; d <= arm; ++d) {
    const int x = px + d;
    const int y = py + d;
    if (x >= 0 && x < canvas.cols) {
      canvas.at<cv::Vec3b>(py, x) = value;  // 横臂
    }
    if (y >= 0 && y < canvas.rows) {
      canvas.at<cv::Vec3b>(y, px) = value;  // 竖臂
    }
  }
}

/**
 * @brief 创建原图尺寸的白色画布
 *
 * 合并图与分层图的统一底图。
 */
cv::Mat CreateWhiteCanvas(int image_size) {
  if (image_size <= 0) {
    throw std::runtime_error("image_size 需 > 0: " + std::to_string(image_size));
  }
  return cv::Mat(image_size, image_size, CV_8UC3, cv::Scalar(255, 255, 255));
}

/**
 * @brief 在已有画布上绘制一个网格层的全部锚点
 *
 * 校验层配置合法性后，把每个网格单元中心锚点 ((j + 0.5) * stride,
 * (i + 0.5) * stride) 按层配置的形状绘制到画布上。
 */
void DrawLayer(cv::Mat& canvas, const AnchorLayer& layer) {
  const int image_size = canvas.cols;
  if (layer.grid <= 0 || layer.stride <= 0 ||
      layer.grid * layer.stride != image_size) {
    throw std::runtime_error(
        "层配置非法: grid=" + std::to_string(layer.grid) +
        ", stride=" + std::to_string(layer.stride) +
        ", image_size=" + std::to_string(image_size));
  }

  // 网格单元中心锚点 -> 原图像素坐标，按层配置的形状绘制标记。
  for (int i = 0; i < layer.grid; ++i) {
    const int py = cvRound((i + 0.5) * layer.stride);
    for (int j = 0; j < layer.grid; ++j) {
      const int px = cvRound((j + 0.5) * layer.stride);
      if (layer.marker == Marker::kCross) {
        DrawCross(canvas, px, py, layer.arm, layer.color);
      } else {
        DrawPixel(canvas, px, py, layer.color);
      }
    }
  }
}

}  // namespace

cv::Mat DrawAnchorMap(int image_size, const std::vector<AnchorLayer>& layers) {
  // 白色画布：原图（网络输入）尺寸，全部层依次绘于同一画布。
  cv::Mat canvas = CreateWhiteCanvas(image_size);
  for (const AnchorLayer& layer : layers) {
    DrawLayer(canvas, layer);
  }
  return canvas;
}

cv::Mat DrawLayerMap(int image_size, const AnchorLayer& layer) {
  // 白色画布：原图（网络输入）尺寸，仅绘制该层锚点。
  cv::Mat canvas = CreateWhiteCanvas(image_size);
  DrawLayer(canvas, layer);
  return canvas;
}

cv::Mat ConcatAnchorMaps(const std::vector<cv::Mat>& maps) {
  if (maps.empty()) {
    throw std::runtime_error("水平拼接失败: 图像列表为空");
  }
  for (size_t i = 1; i < maps.size(); ++i) {
    if (maps[i].size() != maps[0].size() || maps[i].type() != maps[0].type()) {
      throw std::runtime_error("水平拼接失败: 各图像尺寸/类型不一致 (index " +
                               std::to_string(i) + ")");
    }
  }
  cv::Mat result;
  cv::hconcat(maps, result);
  return result;
}

std::string SaveAnchorMap(const cv::Mat& anchor_map, int image_size,
                          const std::string& output_dir,
                          const std::string& suffix) {
  const fs::path out_dir(output_dir);
  fs::create_directories(out_dir);
  const std::string filename =
      "anchor_map_" + std::to_string(image_size) + suffix + ".png";
  const fs::path out_path = out_dir / filename;
  if (!cv::imwrite(out_path.string(), anchor_map)) {
    throw std::runtime_error("保存锚点图失败: " + out_path.string());
  }
  return filename;
}

}  // namespace draw_anchor
