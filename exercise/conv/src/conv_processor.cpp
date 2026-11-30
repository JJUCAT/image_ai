/**
 * @file conv_processor.cpp
 * @brief 卷积算子处理实现
 *
 * @details
 * 卷积练习的核心：
 *  - Convolve2D：手工滑动窗口卷积，核中心对准图像每个像素，
 *    核尺寸为奇数；边界补齐选用复制边缘像素（BORDER_REPLICATE，
 *    注意 cv::filter2D 默认边界为 BORDER_REFLECT_101，二者仅边缘像素不同）；
 *  - Sobel：分别用 Gx、Gy 两个 3x3 核卷积，合成梯度幅值
 *    sqrt(Gx^2 + Gy^2)；
 *  - Laplacian：用 3x3 拉普拉斯核卷积，响应取绝对值（有正有负）；
 *  - S1x / S1y：一维对称平滑卷积，核分别为 [1, 2, 1]（x 方向）
 *    与 [1, 2, 1]^T（y 方向）；
 *  - D1x / D1y：一维中心差分卷积，核分别为 [-1, 0, 1]（x 方向）
 *    与 [-1, 0, 1]^T（y 方向）；
 *  - 卷积类结果按最小最大归一化到 [0, 255] 转回 8U 便于显示；
 *  - PoolN：N x N 非重叠窗口最大池化下采样，尺寸缩小为原来的 1/N，
 *    值域保持原图 [0, 255]，不做归一化。
 */

#include "conv/conv_processor.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace conv {

namespace {
namespace fs = std::filesystem;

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
 * @brief 将图像最小最大归一化到 [0, 255] 并转回 8U
 *
 * 卷积结果（梯度、拉普拉斯响应）超出显示范围，归一化后可正常查看。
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

/**
 * @brief 对图像每个通道执行卷积算子
 *
 * @tparam Op 单通道卷积函数（输入输出均为 CV_32F）
 * @param image 输入图像（BGR 8U）
 * @param op    单通道卷积函数
 * @return 各通道卷积结果合并后的图像（BGR 8U，已归一化）
 */
template <typename Op>
cv::Mat ApplyPerChannel(const cv::Mat& image, Op op) {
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
 * @brief Sobel 卷积：Gx/Gy 梯度幅值
 */
cv::Mat ApplySobel(const cv::Mat& image) {
  return ApplyPerChannel(image, [](const cv::Mat& ch) {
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
  return ApplyPerChannel(image, [](const cv::Mat& ch) {
    cv::Mat lap = Convolve2D(ch, kLaplacian);
    cv::absdiff(lap, cv::Scalar::all(0.0), lap);
    return lap;
  });
}

/**
 * @brief S1x 卷积：x 方向一维对称平滑 [1, 2, 1]
 */
cv::Mat ApplySmooth1X(const cv::Mat& image) {
  return ApplyPerChannel(image,
                         [](const cv::Mat& ch) { return Convolve2D(ch, kSmooth1X); });
}

/**
 * @brief S1y 卷积：y 方向一维对称平滑 [1, 2, 1]^T
 */
cv::Mat ApplySmooth1Y(const cv::Mat& image) {
  return ApplyPerChannel(image,
                         [](const cv::Mat& ch) { return Convolve2D(ch, kSmooth1Y); });
}

/**
 * @brief D1x 卷积：x 方向一维中心差分 [-1, 0, 1]
 */
cv::Mat ApplyDiff1X(const cv::Mat& image) {
  return ApplyPerChannel(image,
                         [](const cv::Mat& ch) { return Convolve2D(ch, kDiff1X); });
}

/**
 * @brief D1y 卷积：y 方向一维中心差分 [-1, 0, 1]^T
 */
cv::Mat ApplyDiff1Y(const cv::Mat& image) {
  return ApplyPerChannel(image,
                         [](const cv::Mat& ch) { return Convolve2D(ch, kDiff1Y); });
}

/**
 * @brief 对单通道 8U 图像做最大池化下采样
 *
 * 以 factor x factor 的非重叠窗口逐窗口取最大值，图像尺寸缩小为
 * 原来的 1/factor。末尾不足一整窗的部分按实际窗口（截断到图像
 * 边界）参与计算，输出尺寸为 ceil(H/factor) x ceil(W/factor)。
 *
 * @param src    输入图像（CV_8U，单通道）
 * @param factor 池化缩小倍数（>=2）
 * @return 池化结果（CV_8U，单通道）
 */
cv::Mat MaxPool8U(const cv::Mat& src, int factor) {
  CV_Assert(src.type() == CV_8U && src.channels() == 1);
  CV_Assert(factor >= 2);

  const int out_h = (src.rows + factor - 1) / factor;
  const int out_w = (src.cols + factor - 1) / factor;
  cv::Mat dst(out_h, out_w, CV_8U);

  for (int oy = 0; oy < out_h; ++oy) {
    const int y0 = oy * factor;
    const int y1 = std::min(y0 + factor, src.rows);
    for (int ox = 0; ox < out_w; ++ox) {
      const int x0 = ox * factor;
      const int x1 = std::min(x0 + factor, src.cols);
      uchar max_val = 0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          max_val = std::max(max_val, src.at<uchar>(y, x));
        }
      }
      dst.at<uchar>(oy, ox) = max_val;
    }
  }
  return dst;
}

/**
 * @brief 最大池化：逐通道 N x N 窗口取最大值后合成
 *
 * 与卷积类算子不同，池化不改变值域，输出直接保持原图 [0, 255]，
 * 不做 min-max 归一化。
 */
cv::Mat ApplyPool(const cv::Mat& image, int factor) {
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  for (auto& ch : channels) {
    ch = MaxPool8U(ch, factor);
  }
  cv::Mat merged;
  cv::merge(channels, merged);
  return merged;
}

/**
 * @brief 从 "poolN" 中解析池化缩小倍数 N
 *
 * @param name 算子名（小写，形如 "pool2"）
 * @return 池化倍数 N
 *
 * @exception std::runtime_error 倍数小于 2 时抛出（配置加载已校验，
 *            此处为防御性检查）
 */
int ParsePoolFactor(const std::string& name) {
  const int factor = std::stoi(name.substr(4));
  if (factor < 2) {
    throw std::runtime_error("池化倍数需 >= 2: " + name);
  }
  return factor;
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
 * @brief 按算子名分发到对应实现（sobel / laplacian / s1x / s1y / d1x / d1y / poolN）
 */
cv::Mat ApplyOp(const cv::Mat& image, const std::string& op) {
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
  if (name.rfind("pool", 0) == 0) {
    return ApplyPool(image, ParsePoolFactor(name));
  }
  throw std::runtime_error("未知卷积算子: " + op);
}

}  // namespace

std::vector<StageImage> RunFlow(
    const cv::Mat& image,
    const std::vector<std::vector<std::string>>& flow) {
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
        next.push_back(StageImage{ApplyOp(input.image, name),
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

}  // namespace conv
