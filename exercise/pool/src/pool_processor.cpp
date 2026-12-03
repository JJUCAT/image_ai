/**
 * @file pool_processor.cpp
 * @brief 池化算子处理实现
 *
 * @details
 * 池化练习的核心：
 *  - 池化窗口：N x N 非重叠窗口（N >= 2），逐窗口聚合为一个输出像素；
 *    末尾不足一整窗的部分按实际窗口（截断到图像边界）参与计算，
 *    输出尺寸为 ceil(H/N) x ceil(W/N)；
 *  - MaxPool：窗口内取最大值，值域保持原图 [0, 255]；
 *  - AvgPool：窗口内取均值，cv::saturate_cast 取整（含饱和）；
 *  - GlobalAvgPool：整图单值均值，输出尺寸缩小为 1 x 1；
 *  - RandomPool：按窗口内像素值占比 p_i = v_i / Σv 做多项分布采样，
 *    随机数种子来自 config 的 "seed"，结果为窗口内真实像素值；
 *  - L2Pool：窗口内 sqrt(Σ v_i^2)（同 PyTorch LPPool2d），结果可能
 *    超出 [0, 255]，逐通道合并后按最小最大归一化转回 8U 便于显示；
 *  - MedianPool：窗口内取中位数，偶数个像素取中间两值均值；
 *  - 卷积前置算子（与 conv 包实现一致，作为池化的前置串行阶段）：
 *    sobel（Sobel 梯度幅值，输入先转灰度、输出单通道灰度图）、
 *    laplacian（3x3 拉普拉斯）、s1x / s1y（一维对称平滑 [1, 2, 1]
 *    及其转置）、d1x / d1y（一维中心差分 [-1, 0, 1] 及其转置）；
 *    卷积结果按最小最大归一化转回 8U 后进入后续池化阶段；
 *  - 与卷积类算子不同，除 L2 池化外均不改变值域，输出直接保持原图
 *    [0, 255]，不做 min-max 归一化；
 *  - SaveCombinedResult：将一组结果拼接为对比大图，单元格尺寸取全部
 *    结果图中的最大高度与最大宽度，每张结果图最近邻插值缩放到单元格
 *    尺寸（不修改像素值，sobel 等大图缩放后与原件一致），最近邻插值
 *    放大 2 倍（不修改像素值），文件名按行标注各格算子方法。
 */

#include "pool/pool_processor.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace pool {

namespace {
namespace fs = std::filesystem;

/**
 * @brief 对单通道 8U 图像做 N x N 非重叠窗口池化（输出 8U）
 *
 * 以 factor x factor 的非重叠窗口逐窗口聚合，图像尺寸缩小为原来的
 * 1/factor。末尾不足一整窗的部分按实际窗口（截断到图像边界）参与
 * 计算，输出尺寸为 ceil(H/factor) x ceil(W/factor)。
 *
 * @param src    输入图像（CV_8U，单通道）
 * @param factor 窗口边长（>= 2）
 * @param agg    窗口聚合函数：接收窗口内像素值集合，返回池化输出值
 * @return 池化结果（CV_8U，单通道），输出值经 cv::saturate_cast
 *         取整（含饱和）
 */
template <typename Agg>
cv::Mat PoolWindow8U(const cv::Mat& src, int factor, Agg agg) {
  CV_Assert(src.type() == CV_8U && src.channels() == 1);
  CV_Assert(factor >= 2);

  const int out_h = (src.rows + factor - 1) / factor;
  const int out_w = (src.cols + factor - 1) / factor;
  cv::Mat dst(out_h, out_w, CV_8U);

  std::vector<uchar> window;
  window.reserve(static_cast<size_t>(factor) * factor);
  for (int oy = 0; oy < out_h; ++oy) {
    const int y0 = oy * factor;
    const int y1 = std::min(y0 + factor, src.rows);
    for (int ox = 0; ox < out_w; ++ox) {
      const int x0 = ox * factor;
      const int x1 = std::min(x0 + factor, src.cols);
      window.clear();
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          window.push_back(src.at<uchar>(y, x));
        }
      }
      dst.at<uchar>(oy, ox) = cv::saturate_cast<uchar>(agg(window));
    }
  }
  return dst;
}

/**
 * @brief 对单通道 8U 图像做 N x N 非重叠窗口池化（输出 CV_32F，不饱和）
 *
 * 供 L2 池化等结果可能超出 [0, 255] 的方法使用：保留浮点原值，
 * 由调用方决定后续处理（如最小最大归一化）。
 *
 * @param src    输入图像（CV_8U，单通道）
 * @param factor 窗口边长（>= 2）
 * @param agg    窗口聚合函数：接收窗口内像素值集合，返回池化输出值
 * @return 池化结果（CV_32F，单通道），尺寸 ceil(H/factor) x ceil(W/factor)
 */
template <typename Agg>
cv::Mat PoolWindow32F(const cv::Mat& src, int factor, Agg agg) {
  CV_Assert(src.type() == CV_8U && src.channels() == 1);
  CV_Assert(factor >= 2);

  const int out_h = (src.rows + factor - 1) / factor;
  const int out_w = (src.cols + factor - 1) / factor;
  cv::Mat dst(out_h, out_w, CV_32F);

  std::vector<uchar> window;
  window.reserve(static_cast<size_t>(factor) * factor);
  for (int oy = 0; oy < out_h; ++oy) {
    const int y0 = oy * factor;
    const int y1 = std::min(y0 + factor, src.rows);
    for (int ox = 0; ox < out_w; ++ox) {
      const int x0 = ox * factor;
      const int x1 = std::min(x0 + factor, src.cols);
      window.clear();
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          window.push_back(src.at<uchar>(y, x));
        }
      }
      dst.at<float>(oy, ox) = static_cast<float>(agg(window));
    }
  }
  return dst;
}

/**
 * @brief 最大值聚合：窗口内取最大值
 */
double MaxAgg(const std::vector<uchar>& window) {
  return static_cast<double>(*std::max_element(window.begin(), window.end()));
}

/**
 * @brief 均值聚合：窗口内像素均值（浮点累加）
 */
double AvgAgg(const std::vector<uchar>& window) {
  const double sum = std::accumulate(window.begin(), window.end(), 0.0);
  return sum / static_cast<double>(window.size());
}

/**
 * @brief 中位数聚合：奇数个取中间值，偶数个取中间两值均值
 */
double MedianAgg(const std::vector<uchar>& window) {
  std::vector<uchar> sorted = window;
  const size_t mid = sorted.size() / 2;
  std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
  const double upper = static_cast<double>(sorted[mid]);
  if (sorted.size() % 2 == 1) {
    return upper;
  }
  // 偶数个：nth_element 后前半段最大值即左侧中间值。
  const double lower = static_cast<double>(
      *std::max_element(sorted.begin(), sorted.begin() + mid));
  return (lower + upper) / 2.0;
}

/**
 * @brief L2 范数聚合：sqrt(Σ v_i^2)（同 PyTorch LPPool2d, norm_type=2）
 */
double L2Agg(const std::vector<uchar>& window) {
  double sum2 = 0.0;
  for (uchar v : window) {
    sum2 += static_cast<double>(v) * static_cast<double>(v);
  }
  return std::sqrt(sum2);
}

/**
 * @brief 随机池化采样：按像素值占比 p_i = v_i / Σv 做多项分布采样
 *
 * Zeiler & Fergus (2013) 随机池化：窗口内每个像素被选中的概率与其
 * 值占比成正比，实现为在累积分布上掷均匀随机点。
 *
 * @param window 窗口内像素值集合
 * @param rng    随机数引擎（由 RunFlow 按配置种子创建）
 * @return 被采样像素值；窗口全 0 时返回 0
 */
double RandomAgg(const std::vector<uchar>& window, std::mt19937& rng) {
  const double sum = std::accumulate(window.begin(), window.end(), 0.0);
  if (sum <= 0.0) {
    return 0.0;
  }
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double point = uniform(rng) * sum;
  double acc = 0.0;
  for (uchar v : window) {
    acc += static_cast<double>(v);
    if (acc >= point) {
      return static_cast<double>(v);
    }
  }
  return static_cast<double>(window.back());  // 浮点误差兜底
}

/**
 * @brief 将图像最小最大归一化到 [0, 255] 并转回 8U
 *
 * L2 池化结果超出显示范围，归一化后可正常查看。
 */
cv::Mat NormalizeTo8U(const cv::Mat& src) {
  double min_val = 0.0, max_val = 0.0;
  cv::minMaxLoc(src, &min_val, &max_val);

  cv::Mat dst;
  if (max_val - min_val < 1e-9) {
    src.convertTo(dst, CV_8U, 0.0, 0.0);
    return dst;
  }
  const double scale = 255.0 / (max_val - min_val);
  src.convertTo(dst, CV_8U, scale, -min_val * scale);
  return dst;
}

// ---- 卷积前置算子（与 conv 包实现逐字一致） ----

/// 3x3 Sobel X 方向梯度核。
const cv::Mat kSobelX = (cv::Mat_<float>(3, 3) << -1, 0, 1,
                                                  -2, 0, 2,
                                                  -1, 0, 1);

/// 3x3 Sobel Y 方向梯度核。
const cv::Mat kSobelY = (cv::Mat_<float>(3, 3) << -1, -2, -1,
                                                   0,  0,  0,
                                                   1,  2,  1);

/// 3x3 Laplacian 核。
const cv::Mat kLaplacian = (cv::Mat_<float>(3, 3) <<  0,  1,  0,
                                                      1, -4,  1,
                                                      0,  1,  0);

/// 1x3 对称平滑核（x 方向）：[1, 2, 1]。
const cv::Mat kSmooth1X = (cv::Mat_<float>(1, 3) << 1, 2, 1);

/// 3x1 对称平滑核（y 方向）：[1, 2, 1]^T。
const cv::Mat kSmooth1Y = (cv::Mat_<float>(3, 1) << 1, 2, 1);

/// 1x3 中心差分核（x 方向）：[-1, 0, 1]。
const cv::Mat kDiff1X = (cv::Mat_<float>(1, 3) << -1, 0, 1);

/// 3x1 中心差分核（y 方向）：[-1, 0, 1]^T。
const cv::Mat kDiff1Y = (cv::Mat_<float>(3, 1) << -1, 0, 1);

/**
 * @brief 对单通道浮点图像执行手工卷积
 *
 * @param src    输入图像（CV_32F，单通道）
 * @param kernel 卷积核（奇数尺寸）
 * @return 卷积结果（CV_32F，单通道，尺寸同 src）
 *
 * 边界补齐方式为复制边缘像素（BORDER_REPLICATE）。注意 cv::filter2D
 * 默认边界为 BORDER_REFLECT_101，二者仅在边缘像素处有差异。
 * 滑动窗口逐像素求核加权和。
 */
cv::Mat Convolve2D(const cv::Mat& src, const cv::Mat& kernel) {
  CV_Assert(src.type() == CV_32F && src.channels() == 1);
  const int kh = kernel.rows;
  const int kw = kernel.cols;
  CV_Assert(kh % 2 == 1 && kw % 2 == 1);

  // 边缘补齐：上下左右各扩 (核尺寸-1)/2 像素。
  cv::Mat padded;
  cv::copyMakeBorder(src, padded, kh / 2, kh / 2, kw / 2, kw / 2,
                     cv::BORDER_REPLICATE);

  cv::Mat dst = cv::Mat::zeros(src.size(), CV_32F);
  for (int y = 0; y < src.rows; ++y) {
    for (int x = 0; x < src.cols; ++x) {
      float sum = 0.0f;
      for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
          sum += padded.at<float>(y + ky, x + kx) * kernel.at<float>(ky, kx);
        }
      }
      dst.at<float>(y, x) = sum;
    }
  }
  return dst;
}

/**
 * @brief 对图像逐通道执行浮点卷积并合并
 *
 * @tparam Op 单通道卷积函数（输入输出均为 CV_32F）
 * @param image 输入图像（BGR 8U）
 * @param op    单通道卷积函数
 * @return 各通道卷积结果合并后的图像（BGR 8U，已归一化），随后进入
 *         后续池化阶段
 */
template <typename Op>
cv::Mat ApplyConvPerChannel(const cv::Mat& image, Op op) {
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  for (auto& ch : channels) {
    cv::Mat ch_float;
    ch.convertTo(ch_float, CV_32F);
    ch = op(ch_float);
  }
  cv::Mat merged;
  cv::merge(channels, merged);
  return NormalizeTo8U(merged);
}

/**
 * @brief Sobel 卷积：先转灰度，再算 Gx/Gy 梯度幅值
 *
 * Sobel 为单通道灰度算子：输入 BGR 彩色图先转灰度，输出为
 * 1 通道灰度图；后续池化阶段均在单通道上进行，随机池化不会
 * 再产生通道拼接的伪彩色。
 */
cv::Mat ApplySobel(const cv::Mat& image) {
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  return ApplyConvPerChannel(gray, [](const cv::Mat& ch) {
    cv::Mat gx = Convolve2D(ch, kSobelX);
    cv::Mat gy = Convolve2D(ch, kSobelY);
    cv::Mat mag;
    cv::magnitude(gx, gy, mag);
    return mag;
  });
}

/**
 * @brief Laplacian 卷积：3x3 拉普拉斯响应（取绝对值）
 */
cv::Mat ApplyLaplacian(const cv::Mat& image) {
  return ApplyConvPerChannel(image, [](const cv::Mat& ch) {
    cv::Mat lap = Convolve2D(ch, kLaplacian);
    cv::absdiff(lap, cv::Scalar::all(0.0), lap);
    return lap;
  });
}

/**
 * @brief S1x 卷积：x 方向一维对称平滑 [1, 2, 1]
 */
cv::Mat ApplySmooth1X(const cv::Mat& image) {
  return ApplyConvPerChannel(image,
                             [](const cv::Mat& ch) { return Convolve2D(ch, kSmooth1X); });
}

/**
 * @brief S1y 卷积：y 方向一维对称平滑 [1, 2, 1]^T
 */
cv::Mat ApplySmooth1Y(const cv::Mat& image) {
  return ApplyConvPerChannel(image,
                             [](const cv::Mat& ch) { return Convolve2D(ch, kSmooth1Y); });
}

/**
 * @brief D1x 卷积：x 方向一维中心差分 [-1, 0, 1]
 */
cv::Mat ApplyDiff1X(const cv::Mat& image) {
  return ApplyConvPerChannel(image,
                             [](const cv::Mat& ch) { return Convolve2D(ch, kDiff1X); });
}

/**
 * @brief D1y 卷积：y 方向一维中心差分 [-1, 0, 1]^T
 */
cv::Mat ApplyDiff1Y(const cv::Mat& image) {
  return ApplyConvPerChannel(image,
                             [](const cv::Mat& ch) { return Convolve2D(ch, kDiff1Y); });
}

// ---- 池化算子 ----

/**
 * @brief 对图像逐通道执行窗口池化并合并
 *
 * @tparam Agg 窗口聚合函数（输入窗口像素值集合，返回池化输出值）
 * @param image  输入图像（BGR 8U）
 * @param factor 窗口边长（>= 2）
 * @param agg    窗口聚合函数
 * @return 各通道池化结果合并后的图像（BGR 8U，值域保持原图范围）
 */
template <typename Agg>
cv::Mat ApplyWindowPool(const cv::Mat& image, int factor, Agg agg) {
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  for (auto& ch : channels) {
    ch = PoolWindow8U(ch, factor, agg);
  }
  cv::Mat merged;
  cv::merge(channels, merged);
  return merged;
}

/**
 * @brief 最大池化：逐通道 N x N 窗口取最大值后合成
 */
cv::Mat ApplyMaxPool(const cv::Mat& image, int factor) {
  return ApplyWindowPool(image, factor, MaxAgg);
}

/**
 * @brief 平均池化：逐通道 N x N 窗口取均值后合成
 */
cv::Mat ApplyAvgPool(const cv::Mat& image, int factor) {
  return ApplyWindowPool(image, factor, AvgAgg);
}

/**
 * @brief 中值池化：逐通道 N x N 窗口取中位数后合成
 */
cv::Mat ApplyMedianPool(const cv::Mat& image, int factor) {
  return ApplyWindowPool(image, factor, MedianAgg);
}

/**
 * @brief 随机池化：逐通道 N x N 窗口按像素值占比采样后合成
 *
 * @param image 输入图像（BGR 8U）
 * @param factor 窗口边长（>= 2）
 * @param rng   随机数引擎（按配置种子创建）
 */
cv::Mat ApplyRandomPool(const cv::Mat& image, int factor, std::mt19937& rng) {
  return ApplyWindowPool(image, factor,
                         [&rng](const std::vector<uchar>& window) {
                           return RandomAgg(window, rng);
                         });
}

/**
 * @brief 对单通道 8U 图像做全局平均池化
 *
 * @param src 输入图像（CV_8U，单通道）
 * @return 全图均值（CV_8U，单通道，1 x 1）
 */
cv::Mat GlobalAvgPool8U(const cv::Mat& src) {
  CV_Assert(src.type() == CV_8U && src.channels() == 1);
  const double mean = cv::mean(src)[0];
  cv::Mat dst(1, 1, CV_8U);
  dst.at<uchar>(0, 0) = cv::saturate_cast<uchar>(mean);
  return dst;
}

/**
 * @brief 全局平均池化：逐通道整图均值后合成，输出尺寸缩小为 1 x 1
 */
cv::Mat ApplyGlobalAvgPool(const cv::Mat& image) {
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  for (auto& ch : channels) {
    ch = GlobalAvgPool8U(ch);
  }
  cv::Mat merged;
  cv::merge(channels, merged);
  return merged;
}

/**
 * @brief L2 池化：逐通道窗口 sqrt(Σ v^2)，合并后最小最大归一化
 *
 * N x N 窗口内 L2 范数最大可达 255 * N，超出 [0, 255]；与卷积类
 * 算子一致，按最小最大归一化到 [0, 255] 转回 8U 便于显示。
 */
cv::Mat ApplyL2Pool(const cv::Mat& image, int factor) {
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  for (auto& ch : channels) {
    ch = PoolWindow32F(ch, factor, L2Agg);
  }
  cv::Mat merged;
  cv::merge(channels, merged);
  return NormalizeTo8U(merged);
}

/**
 * @brief 从窗口池化算子名中解析窗口边长 N（如 "max2" -> 2）
 *
 * @param digits 算子名去除方法前缀后的数字部分
 * @param name   完整算子名（用于报错）
 * @return 窗口边长 N
 *
 * @exception std::runtime_error 数字部分缺失、含非数字字符或 N < 2
 *            时抛出（配置加载已校验，此处为防御性检查）
 */
int ParseWindow(const std::string& digits, const std::string& name) {
  if (digits.empty() ||
      !std::all_of(digits.begin(), digits.end(),
                   [](unsigned char c) { return std::isdigit(c) != 0; })) {
    throw std::runtime_error("池化窗口边长需为 >= 2 的整数: " + name);
  }
  long factor = 0;
  try {
    factor = std::stol(digits);
  } catch (const std::exception&) {
    throw std::runtime_error("池化窗口边长超出范围: " + name);
  }
  if (factor < 2) {
    throw std::runtime_error("池化窗口边长需 >= 2: " + name);
  }
  return static_cast<int>(factor);
}

/**
 * @brief 将字符串转为小写
 */
std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

/**
 * @brief 按算子名分发到对应实现
 *
 * 卷积前置算子：sobel / laplacian / s1x / s1y / d1x / d1y（先卷积，
 * 结果归一化到 8U 后进入后续池化阶段）；池化算子：maxN / avgN / gap /
 * randN / l2N / medianN。
 */
cv::Mat ApplyOp(const cv::Mat& image, const std::string& op,
                std::mt19937& rng) {
  const std::string name = ToLower(op);
  if (name == "sobel") {
    return ApplySobel(image);
  }
  if (name == "laplacian") {
    return ApplyLaplacian(image);
  }
  if (name == "s1x") {
    return ApplySmooth1X(image);
  }
  if (name == "s1y") {
    return ApplySmooth1Y(image);
  }
  if (name == "d1x") {
    return ApplyDiff1X(image);
  }
  if (name == "d1y") {
    return ApplyDiff1Y(image);
  }
  if (name == "gap") {
    return ApplyGlobalAvgPool(image);
  }
  if (name.rfind("max", 0) == 0) {
    return ApplyMaxPool(image, ParseWindow(name.substr(3), name));
  }
  if (name.rfind("avg", 0) == 0) {
    return ApplyAvgPool(image, ParseWindow(name.substr(3), name));
  }
  if (name.rfind("median", 0) == 0) {
    return ApplyMedianPool(image, ParseWindow(name.substr(6), name));
  }
  if (name.rfind("rand", 0) == 0) {
    return ApplyRandomPool(image, ParseWindow(name.substr(4), name), rng);
  }
  if (name.rfind("l2", 0) == 0) {
    return ApplyL2Pool(image, ParseWindow(name.substr(2), name));
  }
  throw std::runtime_error("未知池化算子: " + op);
}

/**
 * @brief 将一批结果图像拼接为一张对比大图（2 倍最近邻放大）
 *
 * 以全部结果图中的最大高度与最大宽度为单元格尺寸铺开网格：
 *  - 列数 = ceil(sqrt(结果图数量))，行数 = ceil(数量 / 列数)；
 *  - 画布按单元格尺寸铺开，黑色填充；每张结果图按最近邻插值缩放
 *    到单元格尺寸（cv::INTER_NEAREST：每个输出像素都是原图像素的
 *    精确复制，不产生任何新像素值，缩小/放大均保值），单通道结果
 *    （如 sobel 灰度图）先转为 BGR 再放入画布，sobel 等尺寸已达
 *    单元格尺寸的图缩放后与原件逐像素一致，图内不绘制任何标注；
 *  - 拼接后用最近邻插值放大 2 倍（cv::INTER_NEAREST）：每个像素
 *    复制为 2 x 2 同值像素块，不修改任何像素值。
 *
 * @param results    结果图像集合（RunFlow 输出，BGR 8U）
 * @param row_labels 若非空，按行回写算子路径标注（形如
 *                   "r1-max2-avg2-rand2"），用于拼接图文件命名
 * @return 拼接对比大图（BGR 8U，尺寸为单元格网格的 2 倍）；
 *         results 为空时返回空 Mat
 */
cv::Mat StitchResults(const std::vector<StageImage>& results,
                      std::vector<std::string>* row_labels) {
  if (results.empty()) {
    return cv::Mat();
  }
  int cell_h = 0;
  int cell_w = 0;
  for (const auto& result : results) {
    CV_Assert(result.image.type() == CV_8UC1 || result.image.type() == CV_8UC3);
    cell_h = std::max(cell_h, result.image.rows);
    cell_w = std::max(cell_w, result.image.cols);
  }

  const size_t count = results.size();
  const int cols = std::max(
      1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(count)))));
  const int rows = static_cast<int>((count + cols - 1) / cols);

  cv::Mat sheet(rows * cell_h, cols * cell_w, CV_8UC3, cv::Scalar::all(0));
  // 每行的算子路径列表（行序与网格一致），用于拼接图文件命名。
  std::vector<std::vector<std::string>> labels(rows);
  for (size_t i = 0; i < count; ++i) {
    const cv::Mat& tile = results[i].image;
    const int cx = static_cast<int>(i % cols) * cell_w;
    const int cy = static_cast<int>(i / cols) * cell_h;
    // 单通道结果（如 sobel 灰度图）转为 BGR 后放入彩色画布。
    cv::Mat tile_bgr;
    if (tile.channels() == 1) {
      cv::cvtColor(tile, tile_bgr, cv::COLOR_GRAY2BGR);
    } else {
      tile_bgr = tile;
    }
    // 每张图最近邻缩放到单元格尺寸：每个输出像素都是原图像素的
    // 精确复制，不产生任何新像素值（sobel 等尺寸已达单元格尺寸
    // 的图，缩放结果与原件逐像素一致）。
    cv::Mat scaled;
    cv::resize(tile_bgr, scaled, cv::Size(cell_w, cell_h), 0, 0,
               cv::INTER_NEAREST);
    scaled.copyTo(sheet(cv::Rect(cx, cy, cell_w, cell_h)));

    // 按行收集算子路径（去掉开头的 '_'），用于拼接图文件命名。
    std::string label = results[i].op_path;
    if (!label.empty() && label.front() == '_') {
      label.erase(0, 1);
    }
    labels[i / cols].push_back(std::move(label));
  }
  if (row_labels != nullptr) {
    for (int r = 0; r < rows; ++r) {
      std::string text = "r" + std::to_string(r + 1);
      for (const auto& label : labels[r]) {
        text += "-" + label;
      }
      row_labels->push_back(std::move(text));
    }
  }

  // 2 倍最近邻放大：每像素复制为 2 x 2 同值像素块，不修改任何像素值。
  cv::Mat sheet_x2;
  cv::resize(sheet, sheet_x2, cv::Size(), 2.0, 2.0, cv::INTER_NEAREST);
  return sheet_x2;
}

}  // namespace

std::vector<StageImage> RunFlow(
    const cv::Mat& image,
    const std::vector<std::vector<std::string>>& flow,
    uint64_t seed) {
  // 随机池化随机数引擎：按配置种子初始化，保证单张图像确定性可复现。
  std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));

  // 当前阶段输入：初始为原始图像（算子路径为空）。
  std::vector<StageImage> current{StageImage{image, ""}};
  // 收集 flow 每个阶段处理后的特征图像。
  std::vector<StageImage> all_results;

  for (const auto& stage : flow) {
    std::vector<StageImage> next;
    for (const auto& input : current) {
      // 同一张图分别经过本阶段每个并行算子，互不影响。
      for (const auto& op : stage) {
        const std::string name = ToLower(op);
        next.push_back(StageImage{ApplyOp(input.image, name, rng),
                                  input.op_path + "_" + name});
      }
    }
    // 本阶段的全部输出即"该流程后的特征图像"，全部收集；
    // 同时作为下一阶段（若有）的输入继续处理。
    all_results.insert(all_results.end(), next.begin(), next.end());
    current = std::move(next);
  }
  return all_results;
}

std::string SaveResult(const StageImage& result, const std::string& base_name,
                       const std::string& output_dir) {
  const fs::path out_dir(output_dir);
  const std::string filename = base_name + result.op_path + ".png";
  const fs::path out_path = out_dir / filename;
  if (!cv::imwrite(out_path.string(), result.image)) {
    throw std::runtime_error("保存结果图像失败: " + out_path.string());
  }
  return filename;
}

std::string SaveCombinedResult(const std::vector<StageImage>& results,
                               const std::string& base_name,
                               const std::string& output_dir) {
  std::vector<std::string> row_labels;
  const cv::Mat sheet = StitchResults(results, &row_labels);
  if (sheet.empty()) {
    return "";
  }
  // 文件名按行标注各格算子方法，如
  // "1_combine_r1-max2-avg2-rand2_r2-l22-median2.png"。
  std::string rows_text;
  for (const auto& label : row_labels) {
    if (!rows_text.empty()) {
      rows_text += "_";
    }
    rows_text += label;
  }
  const fs::path out_dir(output_dir);
  const std::string filename = base_name + "_combine_" + rows_text + ".png";
  const fs::path out_path = out_dir / filename;
  if (!cv::imwrite(out_path.string(), sheet)) {
    throw std::runtime_error("保存拼接对比图失败: " + out_path.string());
  }
  return filename;
}

}  // namespace pool
