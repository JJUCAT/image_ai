#!/bin/bash
# =============================================================================
# run.sh - 调用程序生成 YOLOv8 锚点图（draw_anchor 功能）
#
# 功能：
#   - 运行顶层 bin/ 目录下的 draw_anchor 程序，在原图 640x640 尺寸上
#     绘制三尺度检测头锚点图（80x80 红色像素 / 40x40 绿色十字星 /
#     20x20 蓝色十字星）；
#   - 结果图像写入 draw_anchor/output/ 目录：合并图 anchor_map_640.png、
#     分层图 anchor_map_640_g<网格>.png（每层一张）、水平拼接图
#     anchor_map_640_g<网格>..._concat.png；
#   - 默认读取 draw_anchor/config/config.json，可通过命令行参数覆盖。
#
# 用法：
#   ./draw_anchor/scripts/run.sh                      # 使用默认配置
#   ./draw_anchor/scripts/run.sh --config <路径>      # 指定配置文件
#   ./draw_anchor/scripts/run.sh --help               # 查看程序帮助
#
# 说明：
#   - 若 bin/draw_anchor 不存在，提示先运行 ./draw_anchor/scripts/build.sh；
#   - 以 draw_anchor 目录为工作目录运行，保证默认配置与输出路径可被找到。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FEATURE_DIR="$(dirname "${SCRIPT_DIR}")"
PROJECT_DIR="$(dirname "${FEATURE_DIR}")"
BIN="${PROJECT_DIR}/bin/draw_anchor"

if [[ ! -x "${BIN}" ]]; then
  echo "[run] 错误: 未找到可执行文件 ${BIN}" >&2
  echo "[run] 请先执行: ./draw_anchor/scripts/build.sh" >&2
  exit 1
fi

# 以 draw_anchor 目录为工作目录运行程序，透传全部参数。
cd "${FEATURE_DIR}"
"${BIN}" "$@"
