/**
 * @file config_loader.h
 * @brief 池化练习配置结构体定义与 JSON 配置加载接口
 *
 * @details
 * 本模块负责定义池化练习所需的全部配置项，并从 JSON 配置文件
 * （config/config.json）中解析、校验并加载这些配置。
 * 配置项语义如下：
 *  - "input"  输入图像所在目录
 *  - "output" 池化结果图像的输出目录
 *  - "seed"   随机池化（randN）随机数种子（可选，非负整数，默认 0；
 *             相同种子与输入可复现同样的随机池化结果）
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
 *  - "sobel" / "laplacian" 卷积前置算子（与 conv 包同名同实现）：
 *             Sobel 梯度幅值 / 3x3 拉普拉斯响应，结果归一化到 8U 后
 *             进入后续池化阶段
 *  - "s1x" / "s1y" 一维对称平滑卷积，核 [1, 2, 1] 及其转置
 *  - "d1x" / "d1y" 一维中心差分卷积，核 [-1, 0, 1] 及其转置
 *  - "maxN"    最大池化：N x N 窗口取最大值，尺寸缩小为原来的 1/N
 *  - "avgN"    平均池化：N x N 窗口取均值，尺寸缩小为原来的 1/N
 *  - "gap"     全局平均池化：整图单值均值，输出尺寸缩小为 1 x 1
 *  - "randN"   随机池化：N x N 窗口按像素值占比采样，尺寸缩小为 1/N
 *  - "l2N"     L2 池化：N x N 窗口内 L2 范数，尺寸缩小为原来的 1/N
 *  - "medianN" 中值池化：N x N 窗口取中位数，尺寸缩小为原来的 1/N
 *
 * @note 算子名大小写不敏感（如 "MAX2" 与 "max2" 等价），
 *       加载时统一归一化为小写；文件名键大小写敏感。
 *       卷积算子仅作为池化的前置串行阶段使用（先卷积后池化）。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef POOL_CONFIG_LOADER_H_
#define POOL_CONFIG_LOADER_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace pool {

/**
 * @brief 一套池化处理流程
 *
 * 外层为串行阶段，内层为该阶段的并行算子名（小写）。
 */
using Flow = std::vector<std::vector<std::string>>;

/**
 * @brief 池化练习配置结构体
 *
 * 保存从 config/config.json 中解析出的全部参数。
 */
struct PoolConfig {
  std::string input_dir;              ///< 输入图像目录路径
  std::string output_dir;             ///< 池化结果图像输出目录路径
  uint64_t seed = 0;                  ///< 随机池化（randN）随机数种子
  std::map<std::string, Flow> flows;  ///< 按文件名匹配规则索引的处理流程
};

/**
 * @brief 从 JSON 配置文件加载并校验池化练习配置
 *
 * @param config_path 配置文件路径（例如 "config/config.json"）
 * @return 解析并校验通过的 PoolConfig 结构体
 *
 * @exception std::runtime_error 文件无法打开、JSON 解析失败、键缺失、
 *            流程为空或算子名未知时抛出，异常消息包含具体原因。
 */
PoolConfig LoadConfig(const std::string& config_path);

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
const Flow* SelectFlow(const PoolConfig& config, const std::string& filename,
                       std::string* matched_key = nullptr);

}  // namespace pool

#endif  // POOL_CONFIG_LOADER_H_
