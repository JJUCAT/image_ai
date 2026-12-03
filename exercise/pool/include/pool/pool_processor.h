/**
 * @file pool_processor.h
 * @brief 池化算子处理接口
 *
 * @details
 * 本模块提供图像池化练习的核心处理逻辑：
 *  - 非重叠窗口池化下采样：窗口 N x N（N >= 2），末尾不足一整窗的
 *    部分按实际窗口（截断到图像边界）参与计算，输出尺寸为
 *    ceil(H/N) x ceil(W/N)；
 *  - 内置池化方法（逐通道独立计算）：
 *    - maxN    最大池化：窗口内取最大值，值域保持原图 [0, 255]；
 *    - avgN    平均池化：窗口内取均值，取整含饱和，值域保持 [0, 255]；
 *    - gap     全局平均池化：整图单值均值，输出尺寸缩小为 1 x 1；
 *    - randN   随机池化：按窗口内像素值占比 p_i = v_i / Σv 做多项
 *              分布采样（Zeiler & Fergus 2013），结果为窗口内真实
 *              像素值；
 *    - l2N     L2 池化：窗口内 sqrt(Σ v_i^2)（同 PyTorch LPPool2d），
 *              结果可能超出 [0, 255]，按最小最大归一化转回 8U；
 *    - medianN 中值池化：窗口内取中位数（偶数个取中间两值均值）；
 *  - 卷积前置算子（与 conv 包实现一致）：sobel（输入先转灰度、输出
 *    单通道灰度图）/ laplacian / s1x / s1y / d1x / d1y，卷积结果
 *    归一化到 8U 后进入后续池化阶段（sobel 后池化在单通道上进行），
 *    用于构造"先卷积后池化"的串行流程；
 *  - 按 config 中的 "flows" 流程处理图像：按图像文件名（精确名/
 *    通配符/"default"）选择一套流程，流程内串行阶段 -> 并行算子，
 *    同一张图分别经过各算子产生多张结果图；
 *  - 将一组结果拼接为对比大图：单元格尺寸取全部结果图中的最大高度
 *    与最大宽度，每张结果图最近邻插值缩放到单元格尺寸（每个输出像素
 *    都是原图像素的精确复制，不产生任何新像素值，sobel 等尺寸已达
 *    单元格尺寸的图缩放后与原件一致），单通道结果（如 sobel 灰度图）
 *    先转为 BGR 再放入画布，图内不绘制任何标注，最近邻插值放大 2 倍
 *    （每像素复制为 2x2 同值块，不修改像素值），文件名按行标注各格
 *    算子方法（SaveCombinedResult）；
 *  - 结果图像写入输出目录。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef POOL_POOL_PROCESSOR_H_
#define POOL_POOL_PROCESSOR_H_

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace pool {

/**
 * @brief 单条流程分支的结果图像
 *
 * 记录处理后的图像与其经历的算子路径（用于输出文件命名）。
 */
struct StageImage {
  cv::Mat image;       ///< 池化结果图像
  std::string op_path; ///< 经历的算子路径，形如 "_max2_avg2"
};

/**
 * @brief 对单张图像执行完整 "flow" 流程
 *
 * 外层数组为串行阶段：上一阶段产出的每张图像都会进入下一阶段；
 * 内层数组为并行算子：同一张图分别经过数组内每个算子，互不影响。
 *
 * @param image 输入图像（BGR 8U）
 * @param flow  图像处理流程（阶段 -> 并行算子名，小写）
 * @param seed  随机池化（randN）随机数种子；相同输入与种子可复现
 *              相同的随机池化结果
 * @return flow 中每个阶段处理后的特征图像：按阶段顺序收集，
 *         每张结果图经哪个算子处理由其 op_path 标识
 *         （如 "_max2_avg2"），非仅最终分支结果
 *
 * @exception std::runtime_error 遇到未知算子时抛出
 */
std::vector<StageImage> RunFlow(
    const cv::Mat& image,
    const std::vector<std::vector<std::string>>& flow,
    uint64_t seed);

/**
 * @brief 将结果图像写入输出目录
 *
 * 文件名 = 输入图像名（去扩展名）+ 算子路径 + ".png"，
 * 例如 test/1.jpg 经 max2 输出 output/1_max2.png。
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
 * @brief 将一批结果图像拼接为一张对比大图并写入输出目录
 *
 * 以全部结果图中的最大高度与最大宽度为单元格尺寸铺开网格：
 * 列数 = ceil(sqrt(结果图数量))，每张结果图最近邻插值缩放到单元格
 * 尺寸（每个输出像素都是原图像素的精确复制，不产生任何新像素值，
 * sobel 等尺寸已达单元格尺寸的图缩放后与原件一致），空白黑色填充，
 * 图内不绘制任何标注；拼接后用最近邻插值放大 2 倍（每像素复制为
 * 2x2 同值像素块，不修改任何像素值）。
 * 文件名按行标注各格算子方法 = 输入图像名（去扩展名）+ "_combine_"
 * + 各行标注（"r行号-算子1-算子2-..."，行间以 "_" 连接）+ ".png"，
 * 例如 test/1.jpg 的结果拼接图输出
 * output/1_combine_r1-max2-avg2-rand2_r2-l22-median2.png。
 *
 * @param results    结果图像集合（RunFlow 输出，BGR 8U）
 * @param base_name  输入图像文件名（不含扩展名）
 * @param output_dir 输出目录路径（需已存在）
 * @return 保存的文件名（不含目录）；results 为空时返回空字符串
 *
 * @exception std::runtime_error 写入失败时抛出
 */
std::string SaveCombinedResult(const std::vector<StageImage>& results,
                               const std::string& base_name,
                               const std::string& output_dir);

}  // namespace pool

#endif  // POOL_POOL_PROCESSOR_H_
