# =============================================================================
# draw_anchor/CMakeLists.txt - draw_anchor 功能（锚点图绘制）构建脚本
#
# 功能：
#   - 编译可执行目标 draw_anchor：在原图 640x640 尺寸上绘制三尺度
#     检测头锚点图（80x80 红色像素 / 40x40 绿色十字星 / 20x20 蓝色十字星）；
#   - 编译选项与公共依赖（OpenCV / spdlog / nlohmann_json / Threads）
#     继承顶层 CMakeLists.txt。
# =============================================================================
add_executable(draw_anchor
  src/main.cpp
  src/config_loader.cpp
  src/anchor_drawer.cpp
)

target_include_directories(draw_anchor PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(draw_anchor PRIVATE
  ${OpenCV_LIBS}
  Threads::Threads
  spdlog::spdlog
)

if(nlohmann_json_FOUND)
  target_link_libraries(draw_anchor PRIVATE nlohmann_json::nlohmann_json)
endif()
