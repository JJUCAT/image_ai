/**
 * @file conv_processor.h
 * @brief 卷积算子处理接口
 *
 * @details
 * 本模块提供图像卷积练习的核心处理逻辑：
 *  - 手工滑动窗口卷积（含边界复制补齐），算子核自定；
 *  - 内置算子：sobel（Sobel 梯度幅值）、laplacian（3x3 拉普拉斯）、
 *    s1x / s1y（一维对称平滑，核 [1, 2, 1] 及其转置）、
 *    d1x / d1y（一维中心差分，核 [-1, 0, 1] 及其转置）、
 *    poolN（N x N 最大池化下采样，N 为缩小倍数）；
 *  - 按 config 中的 "flows" 流程处理图像：按图像文件名（精确名/通配符/
 *    "default"）选择一套流程，流程内串行阶段 -> 并行算子，同一张图
 *    分别经过各算子产生多张结果图；
 *  - 结果图像写入输出目录。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef CONV_CONV_PROCESSOR_H_
#define CONV_CONV_PROCESSOR_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace conv {

/**
 * @brief 单条流程分支的结果图像
 *
 * 记录处理后的图像与其经历的算子路径（用于输出文件命名）。
 */
struct StageImage {
  cv::Mat image;       ///< 卷积结果图像
  std::string op_path; ///< 经历的算子路径，形如 "_sobel_laplacian"
};

/**
 * @brief 对单张图像执行完整 "flow" 流程
 *
 * 外层数组为串行阶段：上一阶段产出的每张图像都会进入下一阶段；
 * 内层数组为并行算子：同一张图分别经过数组内每个算子，互不影响。
 *
 * @param image 输入图像（BGR 8U）
 * @param flow  图像处理流程（阶段 -> 并行算子名，小写）
 * @return flow 中每个阶段处理后的特征图像：按阶段顺序收集，
 *         每张结果图经哪个算子处理由其 op_path 标识
 *         （如 "_sobel_pool2"），非仅最终分支结果
 *
 * @exception std::runtime_error 遇到未知算子时抛出
 */
std::vector<StageImage> RunFlow(const cv::Mat& image,
                                const std::vector<std::vector<std::string>>& flow);

/**
 * @brief 将结果图像写入输出目录
 *
 * 文件名 = 输入图像名（去扩展名）+ 算子路径 + ".png"，
 * 例如 test/0.jpg 经 sobel 输出 output/0_sobel.png。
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

}  // namespace conv

#endif  // CONV_CONV_PROCESSOR_H_
