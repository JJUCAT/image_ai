/**
 * @file anchor_drawer.h
 * @brief draw_anchor 功能锚点图绘制接口
 *
 * @details
 * 本模块提供 YOLOv8 锚点图绘制逻辑：
 *  - 依据配置的检测头网格层（80x80 / 40x40 / 20x20），把每个网格单元
 *    中心的锚点映射回原图 640x640 坐标；
 *  - 在原图尺寸的白色画布上以该层配置颜色的标记绘制全部锚点：
 *    形状由 marker 决定（pixel 单像素 / cross 十字星），
 *    80x80 红色像素 / 40x40 绿色十字星 / 20x20 蓝色十字星；
 *  - 支持三类输出（命名统一为 anchor_map_<边长><后缀>.png）：
 *    合并图（全部层绘于同一画布，无后缀）、分层图（每层一张，
 *    后缀 _g<网格边长>）、水平拼接图（各分层图同尺寸直接拼接，
 *    后缀 _g<边长>..._concat）；
 *  - 结果图像写入输出目录。
 *
 * @author bg11738
 * @version 1.1.0
 */

#ifndef DRAW_ANCHOR_ANCHOR_DRAWER_H_
#define DRAW_ANCHOR_ANCHOR_DRAWER_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "draw_anchor/config_loader.h"

namespace draw_anchor {

/**
 * @brief 在原图尺寸画布上绘制全部检测头的锚点
 *
 * 网格单元 (i, j)（行 i、列 j）中心的锚点映射回原图坐标
 * ((j + 0.5) * stride, (i + 0.5) * stride)，按该层配置的标记形状绘制：
 * pixel 为画布上的一个像素；cross 为过锚点的横竖两条线段（十字星，
 * 臂长半径 arm）。颜色均取该层配置的 color。
 *
 * @param image_size 原图（网络输入）边长，画布为 image_size x image_size
 * @param layers     检测头网格层（80x80 / 40x40 / 20x20）
 * @return 锚点图（BGR 8U，白色背景 + 各层彩色锚点标记）
 *
 * @exception std::runtime_error 层配置非法（grid * stride != image_size）
 *            时抛出
 */
cv::Mat DrawAnchorMap(int image_size, const std::vector<AnchorLayer>& layers);

/**
 * @brief 在原图尺寸画布上绘制单个检测头网格层的锚点
 *
 * 与 DrawAnchorMap 相同的映射与标记规则，但画布上只含该层的锚点。
 *
 * @param image_size 原图（网络输入）边长，画布为 image_size x image_size
 * @param layer      单个检测头网格层
 * @return 该层锚点图（BGR 8U，白色背景 + 该层彩色锚点标记）
 *
 * @exception std::runtime_error 层配置非法（grid * stride != image_size）
 *            时抛出
 */
cv::Mat DrawLayerMap(int image_size, const AnchorLayer& layer);

/**
 * @brief 将多张同尺寸锚点图水平拼接为一张长图
 *
 * @param maps 锚点图列表（须同尺寸同类型，至少一张，按给定顺序拼接）
 * @return 水平拼接结果（宽度为各图宽度之和，高度不变）
 *
 * @exception std::runtime_error 列表为空或尺寸/类型不一致时抛出
 */
cv::Mat ConcatAnchorMaps(const std::vector<cv::Mat>& maps);

/**
 * @brief 将锚点图写入输出目录
 *
 * 文件名 = "anchor_map_" + 原图边长 + suffix + ".png"：
 * 合并图 suffix 为空（anchor_map_640.png）；分层图 suffix 形如
 * "_g80"；水平拼接图 suffix 形如 "_g80_g40_g20_concat"。
 *
 * @param anchor_map 锚点图
 * @param image_size 原图（网络输入）边长（用于文件命名）
 * @param output_dir 输出目录路径（不存在时自动创建）
 * @param suffix     文件名后缀（可为空）
 * @return 保存的文件名（不含目录）
 *
 * @exception std::runtime_error 写入失败时抛出
 */
std::string SaveAnchorMap(const cv::Mat& anchor_map, int image_size,
                          const std::string& output_dir,
                          const std::string& suffix = "");

}  // namespace draw_anchor

#endif  // DRAW_ANCHOR_ANCHOR_DRAWER_H_
