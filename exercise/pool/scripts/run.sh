#!/bin/bash
# =============================================================================
# run.sh - 执行池化练习
#
# 功能：
#   - 运行 bin/ 目录下的 pool 程序对 test/ 图像做池化下采样；
#   - 默认读取 config/config.json，可通过命令行参数覆盖。
#
# 用法：
#   ./scripts/run.sh                      # 使用默认 config/config.json
#   ./scripts/run.sh --config <路径>      # 指定配置文件
#   ./scripts/run.sh --help               # 查看程序帮助
#
# 说明：
#   - 若 bin/pool 不存在，提示先运行 ./scripts/build.sh；
#   - 以项目根目录为工作目录运行，保证默认配置路径可被找到。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BIN="${PROJECT_DIR}/bin/pool"

if [[ ! -x "${BIN}" ]]; then
  echo "[run] 错误: 未找到可执行文件 ${BIN}" >&2
  echo "[run] 请先执行: ./scripts/build.sh" >&2
  exit 1
fi

# 以项目根目录为工作目录运行程序，透传全部参数。
cd "${PROJECT_DIR}"
"${BIN}" "$@"
