#!/bin/bash
# =============================================================================
# build.sh - 编译 YOLOv8 draw_anchor 功能（锚点图绘制）
#
# 功能：
#   - 在顶层 build/ 目录配置并编译 draw_anchor 目标（C++17 + OpenCV 4.2）；
#   - 可执行文件输出到顶层 bin 目录：exercise/YOLOv8/bin/draw_anchor。
#
# 用法：
#   ./draw_anchor/scripts/build.sh
#
# 说明：
#   - 中间编译产物位于顶层 build/ 目录，可执行文件位于顶层 bin/ 目录；
#   - 脚本幂等，重复执行只增量编译。
# =============================================================================
set -euo pipefail

# 定位目录：draw_anchor/scripts -> draw_anchor -> YOLOv8 顶层。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FEATURE_DIR="$(dirname "${SCRIPT_DIR}")"
PROJECT_DIR="$(dirname "${FEATURE_DIR}")"

BIN_DIR="${PROJECT_DIR}/bin"
BUILD_DIR="${PROJECT_DIR}/build"

mkdir -p "${BIN_DIR}" "${BUILD_DIR}"

echo "[build] 配置 CMake (Release, 输出目录=${BIN_DIR})..."
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="${BIN_DIR}"

echo "[build] 编译 draw_anchor..."
cmake --build "${BUILD_DIR}" --target draw_anchor -j"$(nproc)"

echo "[build] 完成: ${BIN_DIR}/draw_anchor"
