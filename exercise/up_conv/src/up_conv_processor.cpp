/**
 * @file up_conv_processor.cpp
 * @brief 上卷积（转置卷积）算子处理实现
 *
 * @details
 * 上卷积练习的核心：
 *  - UpConvolveChannels：多通道上卷积（转置卷积，pad=0，步幅 stride）。
 *    与 conv 包的滑动窗口卷积相反：每个输入像素 (y, x) 按核 "铺开"，
 *    其值乘以核元素累加到输出的 (y*stride+ky, x*stride+kx) 处，
 *    相邻输入像素铺开起点相隔 stride；stride=1 时等价于对零填充
 *    (核尺寸-1) 的输入做核翻转后的普通卷积。输出尺寸为
 *    stride x (H-1) + 核高 乘 stride x (W-1) + 核宽（核 2x2、stride=2
 *    时精确放大 2 倍）；
 *  - 多通道：核层数 = 输入通道数（第 k 层对应第 k 个通道，
 *    OpenCV BGR 顺序），各通道上卷积结果逐元素求和 -> 单通道特征图；
 *  - 特征图按最小最大归一化到 [0, 255] 转回 8U 灰度图便于显示；
 *  - 原图与 flow 各阶段结果图依次水平拼接（各面板补黑对齐高度），
 *    另存 "_concat" 对照图；
 *  - 输出为单通道灰度图，若继续进入下一阶段（链式流程），
 *    下一算子的核须为单层（层数 = 输入通道数）。
 */

#include "up_conv/up_conv_processor.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace up_conv {

namespace {
namespace fs = std::filesystem;

/**
 * @brief 计算上卷积输出尺寸：stride x (输入尺寸 - 1) + 核尺寸
 */
int stride_size(int in_size, int stride, int kernel_size) {
  return stride * (in_size - 1) + kernel_size;
}

/**
 * @brief 多通道上卷积（转置卷积，pad=0，步幅 stride）
 *
 * 每个输入像素 (y, x) 按核 "铺开"：其通道值乘以对应核层的每个元素，
 * 累加到输出 (y*stride+ky, x*stride+kx) 处；相邻输入像素的铺开起点
 * 相隔 stride 个像素，重叠处累加、stride>核尺寸时留空隙（零）。
 * 各通道结果逐元素求和。
 *
 * @param image  输入图像（CV_8U，通道数 = 核层数）
 * @param kernel 上卷积核（stride >= 1，各层尺寸一致）
 * @return 上卷积特征图（CV_32F，单通道，尺寸
 *         stride x (H-1) + 核高 乘 stride x (W-1) + 核宽）
 *
 * @exception std::runtime_error 核层数与输入通道数不符时抛出
 */
cv::Mat UpConvolveChannels(const cv::Mat& image, const Kernel& kernel) {
  CV_Assert(image.depth() == CV_8U);  // 多通道 8U（CV_8UCn），检查深度而非类型。
  CV_Assert(kernel.stride >= 1);
  const int channels = image.channels();
  if (kernel.layers.size() != static_cast<size_t>(channels)) {
    throw std::runtime_error("核层数与输入通道数不符: 核 " +
                             std::to_string(kernel.layers.size()) + " 层, 输入 " +
                             std::to_string(channels) + " 通道");
  }

  // 各层核尺寸一致（config 加载已校验，此处防御性再查）。
  const int kh = static_cast<int>(kernel.layers.front().size());
  const int kw = static_cast<int>(kernel.layers.front().front().size());
  for (const auto& layer : kernel.layers) {
    CV_Assert(static_cast<int>(layer.size()) == kh &&
              static_cast<int>(layer.front().size()) == kw);
  }

  // 输出尺寸：每个输入像素按 stride 间隔铺开 (kw, kh)。
  cv::Mat acc = cv::Mat::zeros(stride_size(image.rows, kernel.stride, kh),
                               stride_size(image.cols, kernel.stride, kw),
                               CV_32F);

  std::vector<cv::Mat> channels_mat;
  cv::split(image, channels_mat);

  const int stride = kernel.stride;
  for (int c = 0; c < channels; ++c) {
    cv::Mat ch_float;
    channels_mat[c].convertTo(ch_float, CV_32F);
    const auto& layer = kernel.layers[c];
    for (int y = 0; y < ch_float.rows; ++y) {
      for (int x = 0; x < ch_float.cols; ++x) {
        const float value = ch_float.at<float>(y, x);
        if (value == 0.0f) {
          continue;  // 零像素对累加无贡献，跳过。
        }
        for (int ky = 0; ky < kh; ++ky) {
          for (int kx = 0; kx < kw; ++kx) {
            acc.at<float>(y * stride + ky, x * stride + kx) +=
                value * static_cast<float>(layer[ky][kx]);
          }
        }
      }
    }
  }
  return acc;
}

/**
 * @brief 将图像最小最大归一化到 [0, 255] 并转回 8U
 *
 * 上卷积累加结果（多层核加权求和）超出显示范围，归一化后可正常查看。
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
 * @brief 执行一次算子：多通道上卷积 + 归一化为灰度图
 */
cv::Mat ApplyKernel(const cv::Mat& image, const Kernel& kernel) {
  return NormalizeTo8U(UpConvolveChannels(image, kernel));
}

/**
 * @brief 将字符串转为小写
 */
std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

}  // namespace

std::vector<StageImage> RunFlow(
    const cv::Mat& image,
    const std::vector<std::vector<std::string>>& flow,
    const std::map<std::string, Kernel>& kernels) {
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
        auto it = kernels.find(name);
        if (it == kernels.end()) {
          throw std::runtime_error("未定义的上卷积核: " + op +
                                   "（须在 config \"kernel\" 节点中定义）");
        }
        next.push_back(StageImage{ApplyKernel(input.image, it->second),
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

/**
 * @brief 将原图与 flow 各阶段结果图依次水平拼接（左原图右特征图）
 *
 * 各面板顶部对齐，高度不足者下方补黑到最大面板高度；灰度结果图
 * 转 3 通道后与原图水平拼接，便于对照查看各阶段放大效果。
 */
cv::Mat MakeConcatImage(const cv::Mat& src,
                        const std::vector<StageImage>& results) {
  CV_Assert(!src.empty());
  if (results.empty()) {
    throw std::runtime_error("流程无结果图像，无法拼接");
  }

  // 最大面板高度（上卷积逐阶段放大，最后一个结果通常最高）。
  int max_rows = src.rows;
  for (const auto& result : results) {
    CV_Assert(!result.image.empty());
    max_rows = std::max(max_rows, result.image.rows);
  }

  // 各面板下方补黑到最大高度（原图与中间结果高度递增，顶部对齐）。
  std::vector<cv::Mat> panels;
  panels.reserve(results.size() + 1);
  const auto pad_panel = [&max_rows](const cv::Mat& panel) {
    cv::Mat padded;
    cv::copyMakeBorder(panel, padded, 0, max_rows - panel.rows, 0, 0,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0));
    return padded;
  };
  panels.push_back(pad_panel(src));
  for (const auto& result : results) {
    cv::Mat bgr;
    if (result.image.channels() == 1) {
      cv::cvtColor(result.image, bgr, cv::COLOR_GRAY2BGR);
    } else {
      bgr = result.image;
    }
    panels.push_back(pad_panel(bgr));
  }

  cv::Mat concat = panels.front();
  for (size_t i = 1; i < panels.size(); ++i) {
    cv::hconcat(concat, panels[i], concat);
  }
  return concat;
}

std::string SaveConcat(const cv::Mat& src,
                       const std::vector<StageImage>& results,
                       const std::vector<std::vector<std::string>>& flow,
                       const std::string& base_name,
                       const std::string& output_dir) {
  const fs::path out_dir(output_dir);
  // 文件名算子路径：按 flow 阶段/算子顺序展开，如 "_tk0_tk1"。
  std::string op_path;
  for (const auto& stage : flow) {
    for (const auto& op : stage) {
      op_path += "_" + ToLower(op);
    }
  }
  const std::string filename = base_name + op_path + "_concat.png";
  const fs::path out_path = out_dir / filename;
  const cv::Mat concat = MakeConcatImage(src, results);
  if (!cv::imwrite(out_path.string(), concat)) {
    throw std::runtime_error("保存拼接图失败: " + out_path.string());
  }
  return filename;
}

}  // namespace up_conv
