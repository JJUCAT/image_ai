/**
 * @file config_loader.h
 * @brief 上卷积练习配置结构体定义与 JSON 配置加载接口
 *
 * @details
 * 本模块负责定义上卷积练习所需的全部配置项，并从 JSON 配置文件
 * （config/config.json）中解析、校验并加载这些配置。
 * 配置项语义如下：
 *  - "input"  输入图像所在目录
 *  - "output" 上卷积结果图像的输出目录
 *  - "kernel" 上卷积核集合：键为核名（如 "tk0"，大小写不敏感，
 *             加载时归一化为小写），值为核定义，两种形式：
 *               对象 {"stride": N, "layers": [...]}：N 为铺开步幅
 *               （>=1，缺省 1），layers 为多层 2D 核；
 *               纯数组 [...]：等价于 stride=1 的对象形式。
 *             layers 外层数组 = 层（层数须与输入图像通道数一致），
 *             中间数组 = 行，内层数组 = 该行元素，各层核尺寸一致，
 *             每层为规则矩形矩阵；
 *  - "flows"  按图像文件名区分的多套处理流程，键为文件名匹配规则，
 *             值为一套流程（外层数组表示串行阶段，内层数组表示该阶段
 *             内的并行算子，图像会分别经过内层数组中的每个算子，
 *             各算子独立互不影响，产生多张结果图）。
 *             算子名即 "kernel" 中的核名，大小写不敏感。
 *             键的匹配优先级：
 *               1. 精确文件名（如 "1.jpg"）；
 *               2. 通配符模式（支持 "*" 任意串、"?" 单字符，如 "*.png"），
 *                  多个模式同时命中时按键名字典序取第一个；
 *               3. "default"（保留键），无任何命中时使用。
 *
 * @note 核名/算子名大小写不敏感（如 "TK0" 与 "tk0" 等价），
 *       加载时统一归一化为小写；文件名键大小写敏感。
 *
 * @author bg11738
 * @version 1.0.0
 */

#ifndef UP_CONV_CONFIG_LOADER_H_
#define UP_CONV_CONFIG_LOADER_H_

#include <map>
#include <string>
#include <vector>

namespace up_conv {

/**
 * @brief 一套图像处理流程
 *
 * 外层为串行阶段，内层为该阶段的并行算子名（小写，即核名）。
 */
using Flow = std::vector<std::vector<std::string>>;

/**
 * @brief 多通道上卷积核
 *
 * stride 为铺开步幅（>=1）：每个输入像素按核铺开写入输出时，
 * 相邻输入像素的铺开起点间隔 stride 个像素；输出尺寸为
 * stride x (输入尺寸-1) + 核尺寸（stride=2 且核 2x2 时精确放大 2 倍）。
 * layers 为多层 2D 核（层数 = 输入图像通道数，逐通道上卷积后求和
 * 输出单通道），各层尺寸一致。
 */
struct Kernel {
  int stride = 1;  ///< 铺开步幅（>=1）
  /// 多层 2D 核（层 -> 行 -> 元素）
  std::vector<std::vector<std::vector<double>>> layers;
};

/**
 * @brief 上卷积练习配置结构体
 *
 * 保存从 config/config.json 中解析出的全部参数。
 */
struct UpConvConfig {
  std::string input_dir;                  ///< 输入图像目录路径
  std::string output_dir;                 ///< 上卷积结果图像输出目录路径
  std::map<std::string, Kernel> kernels;  ///< "kernel" 节点：核名（小写）-> 多层核
  std::map<std::string, Flow> flows;      ///< 按文件名匹配规则索引的处理流程
};

/**
 * @brief 从 JSON 配置文件加载并校验上卷积练习配置
 *
 * @param config_path 配置文件路径（例如 "config/config.json"）
 * @return 解析并校验通过的 UpConvConfig 结构体
 *
 * @exception std::runtime_error 文件无法打开、JSON 解析失败、键缺失、
 *            核定义非法、流程为空或算子名未在 "kernel" 中定义时抛出，
 *            异常消息包含具体原因。
 */
UpConvConfig LoadConfig(const std::string& config_path);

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
const Flow* SelectFlow(const UpConvConfig& config, const std::string& filename,
                       std::string* matched_key = nullptr);

}  // namespace up_conv

#endif  // UP_CONV_CONFIG_LOADER_H_
