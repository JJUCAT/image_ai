/**
 * @file up_conv_processor.h
 * @brief 上卷积（转置卷积）算子处理接口
 *
 * @details
 * 本模块提供图像上卷积练习的核心处理逻辑：
 *  - 多通道上卷积（转置卷积，pad=0，步幅 stride）：输入图像每个通道
 *    与核的对应层做上卷积——每个输入像素按核 "铺开" 加权累加到输出
 *    （输出坐标 = 输入坐标 x stride + 核坐标），各通道结果逐元素求和
 *    得到单通道特征图，输出尺寸为
 *    stride x (H-1) + 核高 乘 stride x (W-1) + 核宽
 *    （核 2x2、stride=2 时精确放大 2 倍）；
 *  - 特征图按最小最大归一化到 [0, 255] 转回 8U 灰度图便于显示；
 *  - 按 config 中的 "flows" 流程处理图像：按图像文件名（精确名/
 *    通配符/"default"）选择一套流程，流程内串行阶段 -> 并行算子
 *    （算子 = "kernel" 节点中定义的核），同一张图分别经过各算子
 *    产生多张结果图；
 *  - 结果图像写入输出目录。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef UP_CONV_UP_CONV_PROCESSOR_H_
#define UP_CONV_UP_CONV_PROCESSOR_H_

#include <map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "up_conv/config_loader.h"

namespace up_conv {

/**
 * @brief 单条流程分支的结果图像
 *
 * 记录处理后的图像与其经历的算子路径（用于输出文件命名）。
 */
struct StageImage {
  cv::Mat image;       ///< 上卷积结果图像（单通道 8U 灰度图）
  std::string op_path; ///< 经历的算子路径，形如 "_tk0"
};

/**
 * @brief 对单张图像执行完整 "flow" 流程
 *
 * 外层数组为串行阶段：上一阶段产出的每张图像都会进入下一阶段；
 * 内层数组为并行算子：同一张图分别经过数组内每个算子，互不影响。
 * 每个算子为一次多通道上卷积：核层数须等于输入图像通道数，
 * 输出恒为单通道 8U 灰度图。
 *
 * @param image   输入图像（BGR 8U）
 * @param flow    图像处理流程（阶段 -> 并行核名，小写）
 * @param kernels 配置中定义的核集合（核名小写 -> 多层核）
 * @return flow 中每个阶段处理后的特征图像：按阶段顺序收集，
 *         每张结果图经哪个算子处理由其 op_path 标识
 *         （如 "_tk0"），非仅最终分支结果
 *
 * @exception std::runtime_error 遇到未定义核名、或核层数与输入
 *            通道数不符时抛出
 */
std::vector<StageImage> RunFlow(
    const cv::Mat& image,
    const std::vector<std::vector<std::string>>& flow,
    const std::map<std::string, Kernel>& kernels);

/**
 * @brief 将结果图像写入输出目录
 *
 * 文件名 = 输入图像名（去扩展名）+ 算子路径 + ".png"，
 * 例如 test/1.jpg 经 tk0 输出 output/1_tk0.png。
 *
 * @param result     结果图像
 * @param base_name  输入图像文件名（不含扩展名）
 * @param output_dir 输出目录路径（需已存在）
 * @return 保存的文件名（不含目录）
 *
 * @exception std::runtime_error 写入失败时抛出
 */
std::string SaveResult(const StageImage& result, const std::string& base_name,
                       const std::string& output_dir);

/**
 * @brief 保存原图与 flow 各阶段结果图依次水平拼接的对照图
 *
 * 拼接面板 = 原图 + flow 收集到的各阶段结果图（按阶段顺序），
 * 各面板顶部对齐，高度不足者下方以黑色（0,0,0）填充到最大面板
 * 高度，灰度结果图转 3 通道后依次水平拼接（左原图右特征图）。
 * 文件名 = 输入图像名（去扩展名）+ flow 全部算子路径 + "_concat.png"，
 * 例如 flow [["tk0"],["tk1"]] 输出 output/2_tk0_tk1_concat.png
 * （原图 | tk0 | tk1 三个面板）。
 *
 * @param src        原始输入图像（BGR 8U）
 * @param results    RunFlow 收集的各阶段结果图像（单通道 8U 灰度图）
 * @param flow       图像处理流程（用于生成文件名的算子路径）
 * @param base_name  输入图像文件名（不含扩展名）
 * @param output_dir 输出目录路径（需已存在）
 * @return 保存的文件名（不含目录）
 *
 * @exception std::runtime_error 结果列表为空或写入失败时抛出
 */
std::string SaveConcat(const cv::Mat& src,
                       const std::vector<StageImage>& results,
                       const std::vector<std::vector<std::string>>& flow,
                       const std::string& base_name,
                       const std::string& output_dir);

}  // namespace up_conv

#endif  // UP_CONV_UP_CONV_PROCESSOR_H_
