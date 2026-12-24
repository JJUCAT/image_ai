# =============================================================================
# CMakeLists.txt - YOLOv8 练习项目顶层构建脚本
#
# 功能：
#   - 公共依赖：OpenCV 4.2（core / imgproc / imgcodecs 等）、nlohmann/json、
#     spdlog 日志库、Threads；
#   - 按"功能子目录"组织：每个功能一个子目录（src + include + config +
#     scripts + output），经 add_subdirectory 产出各自的可执行目标，
#     可执行文件统一输出到顶层 bin/ 目录；
#   - 导出 compile_commands.json 以支持 IDE 智能提示。
#
# 当前功能：
#   - draw_anchor/  绘制三尺度检测头锚点图（80x80/40x40/20x20 映射回原图）
#
# 用法：
#   ./draw_anchor/scripts/build.sh
# =============================================================================
cmake_minimum_required(VERSION 3.10)

project(yolov8
        VERSION 1.0.0
        DESCRIPTION "YOLOv8 练习：按功能子目录组织（锚点图绘制等）"
        LANGUAGES CXX)

# ---- 编译选项 ----
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# 导出编译命令，便于 IDE 智能提示与静态分析。
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- 公共依赖 ----
find_package(OpenCV 4.2 REQUIRED)
find_package(Threads REQUIRED)
find_package(spdlog 1.5 REQUIRED)
# nlohmann/json 通常为单头文件，位于系统 include 路径；若以 CMake 包形式
# 安装则通过 target 链接，否则依赖系统头文件 <nlohmann/json.hpp>。
find_package(nlohmann_json QUIET)

# ---- 功能子目录（新增功能时在此追加 add_subdirectory） ----
add_subdirectory(draw_anchor)
