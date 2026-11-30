/**
 * @file config_loader.h
 * @brief 卷积练习配置结构体定义与 JSON 配置加载接口
 *
 * @details
 * 本模块负责定义卷积练习所需的全部配置项，并从 JSON 配置文件
 * （config/config.json）中解析、校验并加载这些配置。
 * 配置项语义如下：
 *  - "input"  输入图像所在目录
 *  - "output" 卷积结果图像的输出目录
 *  - "flows"  按图像文件名区分的多套处理流程，键为文件名匹配规则，
 *             值为一套流程（外层数组表示串行阶段，内层数组表示该阶段
 *             内的并行算子，图像会分别经过内层数组中的每个算子，
 *             各算子独立互不影响，产生多张结果图）。
 *             键的匹配优先级：
 *               1. 精确文件名（如 "0.jpg"）；
 *               2. 通配符模式（支持 "*" 任意串、"?" 单字符，如 "*.png"），
 *                  多个模式同时命中时按键名字典序取第一个；
 *               3. "default"（保留键），无任何命中时使用。
 *             另外兼容旧版顶层 "flow"：等价于仅含 "default" 一套流程。
 *  - "sobel"     Sobel 卷积（输出梯度幅值）
 *  - "laplacian" Laplacian 卷积（3x3 拉普拉斯算子）
 *  - "s1x" / "s1y" 一维对称平滑卷积，核 [1, 2, 1] 及其转置
 *  - "d1x" / "d1y" 一维中心差分卷积，核 [-1, 0, 1] 及其转置
 *  - "poolN"     N x N 最大池化下采样，N 为池化缩小倍数（N >= 2），
 *                图像尺寸缩小为原来的 1/N
 *
 * @note 算子名大小写不敏感（如 "Laplacian" 与 "laplacian" 等价），
 *       加载时统一归一化为小写；文件名键大小写敏感。
 *
 * @author bg11738
 * @version 1.1.0
 */

#ifndef CONV_CONFIG_LOADER_H_
#define CONV_CONFIG_LOADER_H_

#include <map>
#include <string>
#include <vector>

namespace conv {

/**
 * @brief 一套图像处理流程
 *
 * 外层为串行阶段，内层为该阶段的并行算子名（小写）。
 */
using Flow = std::vector<std::vector<std::string>>;

/**
 * @brief 卷积练习配置结构体
 *
 * 保存从 config/config.json 中解析出的全部参数。
 */
struct ConvConfig {
  std::string input_dir;               ///< 输入图像目录路径
  std::string output_dir;              ///< 卷积结果图像输出目录路径
  std::map<std::string, Flow> flows;   ///< 按文件名匹配规则索引的处理流程
};

/**
 * @brief 从 JSON 配置文件加载并校验卷积练习配置
 *
 * @param config_path 配置文件路径（例如 "config/config.json"）
 * @return 解析并校验通过的 ConvConfig 结构体
 *
 * @exception std::runtime_error 文件无法打开、JSON 解析失败、键缺失、
 *            流程为空或算子名未知时抛出，异常消息包含具体原因。
 */
ConvConfig LoadConfig(const std::string& config_path);

/**
 * @brief 为图像选择处理流程
 *
 * 匹配优先级：精确文件名 > 通配符模式（键名字典序）> "default"。
 *
 * @param config      已加载的配置
 * @param filename    图像文件名（含扩展名，不含目录）
 * @param matched_key 若非空，回写命中的键名（用于日志）
 * @return 命中的流程指针；无命中（且无 "default"）时返回 nullptr
 */
const Flow* SelectFlow(const ConvConfig& config, const std::string& filename,
                       std::string* matched_key = nullptr);

}  // namespace conv

#endif  // CONV_CONFIG_LOADER_H_
