/**
 * @file config_loader.h
 * @brief draw_anchor 功能配置结构体定义与 JSON 配置加载接口
 *
 * @details
 * 本模块负责定义锚点图绘制所需的全部配置项，并从 JSON 配置文件
 * （config/config.json）中解析、校验并加载这些配置。
 * 配置项语义如下：
 *  - "output"     锚点图输出目录；
 *  - "image_size" 原图（网络输入）边长，锚点图完整映射在该尺寸上
 *                 （YOLOv8 默认 640x640）；
 *  - "layers"     检测头网格层定义（自浅层至深层数组），每层：
 *                   - "grid"   该层特征网格边长（如 80 / 40 / 20）；
 *                   - "stride" 相对原图的下采样步长（如 8 / 16 / 32），
 *                     需满足 grid * stride == image_size；
 *                   - "color"  锚点标记颜色，OpenCV BGR 三元素数组
 *                     （第 k 元素对应第 k 通道，如红色 [0, 0, 255]）；
 *                   - "marker" 标记形状（可选，默认 "pixel"）：
 *                     "pixel" 单个像素点 / "cross" 十字星（过锚点的
 *                     横竖两条线段）；
 *                   - "arm"    十字星臂长半径（像素，可选，默认
 *                     stride / 4，仅 marker 为 "cross" 时生效）。
 *
 * @note YOLOv8 三个检测头：P3 stride=8 -> 80x80（6400 锚点，红）、
 *       P4 stride=16 -> 40x40（1600 锚点，绿）、P5 stride=32 -> 20x20
 *       （400 锚点，蓝）；锚点取网格单元中心，映射回原图坐标为
 *       ((j + 0.5) * stride, (i + 0.5) * stride)。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef DRAW_ANCHOR_CONFIG_LOADER_H_
#define DRAW_ANCHOR_CONFIG_LOADER_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace draw_anchor {

/**
 * @brief 锚点标记形状
 */
enum class Marker {
  kPixel,  ///< 单个像素点
  kCross,  ///< 十字星（过锚点的横竖两条线段）
};

/**
 * @brief 单个检测头的网格层
 *
 * grid x grid 的特征网格对应原图上 grid x grid 个锚点，
 * 相邻锚点间隔 stride 个像素。
 */
struct AnchorLayer {
  int grid;          ///< 特征网格边长（如 80 / 40 / 20）
  int stride;        ///< 相对原图的下采样步长（如 8 / 16 / 32）
  cv::Scalar color;  ///< 锚点标记颜色（OpenCV BGR）
  Marker marker = Marker::kPixel;  ///< 标记形状（默认像素点）
  int arm = 1;       ///< 十字星臂长半径（像素，marker 为 kCross 时生效）
};

/**
 * @brief draw_anchor 功能配置结构体
 *
 * 保存从 config/config.json 中解析出的全部参数。
 */
struct DrawAnchorConfig {
  std::string output_dir;           ///< 锚点图输出目录路径
  int image_size = 640;             ///< 原图（网络输入）边长
  std::vector<AnchorLayer> layers;  ///< 检测头网格层（自浅层至深层）
};

/**
 * @brief 从 JSON 配置文件加载并校验锚点图绘制配置
 *
 * @param config_path 配置文件路径（例如 "config/config.json"）
 * @return 解析并校验通过的 DrawAnchorConfig 结构体
 *
 * @exception std::runtime_error 文件无法打开、JSON 解析失败、键缺失、
 *            参数非法（grid * stride != image_size 等）时抛出，
 *            异常消息包含具体原因。
 */
DrawAnchorConfig LoadConfig(const std::string& config_path);

}  // namespace draw_anchor

#endif  // DRAW_ANCHOR_CONFIG_LOADER_H_
