#!/usr/bin/env python3
"""独立复算各算子，与 C++ pool 输出做数值比对验证。

流程与算子均从 config/config.json 读取，按 RunFlow 语义逐阶段串行复算
（卷积前置算子与池化算子），随配置自动适应：
  - 池化为整数运算，要求与 C++ 输出逐像素全等；
  - 卷积（sobel）为浮点运算，累加/开方路径与 C++ 存在舍入差异，
    允许 ±1 的 8U 舍入差。
"""
import glob
import json
import math
import os

import cv2
import numpy as np

OUT = "output"


def windows(img, n):
    """非重叠 N x N 窗口生成器，末尾截断到图像边界。"""
    oh, ow = math.ceil(img.shape[0] / n), math.ceil(img.shape[1] / n)
    for oy in range(oh):
        for ox in range(ow):
            yield oy, ox, img[oy * n:(oy + 1) * n, ox * n:(ox + 1) * n]


def pool_max(img, n):
    oh, ow = math.ceil(img.shape[0] / n), math.ceil(img.shape[1] / n)
    dst = np.zeros((oh, ow, img.shape[2]), img.dtype)
    for oy, ox, w in windows(img, n):
        dst[oy, ox] = w.max(axis=(0, 1))
    return dst


def pool_avg(img, n):
    oh, ow = math.ceil(img.shape[0] / n), math.ceil(img.shape[1] / n)
    dst = np.zeros((oh, ow, img.shape[2]), img.dtype)
    for oy, ox, w in windows(img, n):
        dst[oy, ox] = np.clip(np.round(w.mean(axis=(0, 1))), 0, 255)
    return dst


def pool_median(img, n):
    oh, ow = math.ceil(img.shape[0] / n), math.ceil(img.shape[1] / n)
    dst = np.zeros((oh, ow, img.shape[2]), img.dtype)
    for oy, ox, w in windows(img, n):
        dst[oy, ox] = np.clip(np.round(np.median(w, axis=(0, 1))), 0, 255)
    return dst


def pool_l2_normalized(img, n):
    """L2 池化（逐通道合并后 min-max 归一化到 [0,255]）。"""
    f = img.astype(np.float64)
    oh, ow = math.ceil(f.shape[0] / n), math.ceil(f.shape[1] / n)
    dst = np.zeros((oh, ow, f.shape[2]))
    for oy, ox, w in windows(f, n):
        dst[oy, ox] = np.sqrt((w ** 2).sum(axis=(0, 1)))
    mn, mx = dst.min(), dst.max()
    return np.round((dst - mn) / (mx - mn) * 255).astype(np.uint8)


def pool_gap(img):
    return np.round(img.mean(axis=(0, 1))).astype(np.uint8).reshape(1, 1, -1)


def convolve2d(src, kernel):
    """复刻 conv 包 Convolve2D：float32 顺序累加，BORDER_REPLICATE 补边。"""
    kh, kw = kernel.shape
    padded = np.pad(src, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
    dst = np.zeros(src.shape, np.float32)
    for y in range(src.shape[0]):
        for x in range(src.shape[1]):
            s = np.float32(0.0)
            for j in range(kh):
                for i in range(kw):
                    s = np.float32(s + np.float32(padded[y + j, x + i] * kernel[j, i]))
            dst[y, x] = s
    return dst


def pool_sobel(img):
    """复刻 ApplySobel：先转灰度，单通道 Gx/Gy 梯度幅值，归一化到 8U；
    结果复制为 3 通道以匹配 cv2.imread 读取灰度 PNG 的返回。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)
    ch = gray.astype(np.float32)
    gx = convolve2d(ch, kx)
    gy = convolve2d(ch, ky)
    mag = np.sqrt(gx * gx + gy * gy, dtype=np.float32)
    mn, mx = mag.min(), mag.max()
    out = np.round((mag - mn) / (mx - mn) * 255).astype(np.uint8)
    return np.repeat(out[:, :, None], 3, axis=2)


def apply_op(op, img):
    """复算单个算子（窗口边长取自算子名）。"""
    if op.startswith("max"):
        return pool_max(img, int(op[3:]))
    if op.startswith("avg"):
        return pool_avg(img, int(op[3:]))
    if op.startswith("median"):
        return pool_median(img, int(op[6:]))
    if op.startswith("l2"):
        return pool_l2_normalized(img, int(op[2:]))
    if op == "gap":
        return pool_gap(img)
    if op.startswith("sobel"):
        return pool_sobel(img)
    raise ValueError(f"脚本未覆盖的算子: {op}")


def check(name, expect, actual):
    ok = (expect is not None and actual is not None and
          expect.shape == actual.shape and np.array_equal(expect, actual))
    detail = actual.shape[:2] if actual is not None else "文件缺失"
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def check_tol(name, expect, actual, tol=1):
    diff = np.abs(expect.astype(int) - actual.astype(int))
    ok = diff.max() <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {actual.shape[:2]}"
          f" (与独立复算最大差异 {diff.max()}, 容差 {tol})")
    return ok


def check_rand(base, path, parent, op):
    """随机池化：验证采样值均在对应窗口内、非恒等于 max。"""
    n = int(op[4:])
    rand_img = cv2.imread(f"{OUT}/{base}{path}.png")
    oh, ow = math.ceil(parent.shape[0] / n), math.ceil(parent.shape[1] / n)
    in_window = np.zeros(rand_img.shape[:2] + (3,), bool)
    for oy, ox, w in windows(parent, n):
        for c in range(3):
            in_window[oy, ox, c] = np.isin(rand_img[oy, ox, c], np.unique(w[:, :, c]))
    not_identity = not np.array_equal(rand_img, pool_max(parent, n))
    name = f"{base}{path}"
    print(f"  [{'PASS' if rand_img.shape[:2] == (oh, ow) else 'FAIL'}] {name} 尺寸 {rand_img.shape[:2]}")
    print(f"  [{'PASS' if in_window.all() else 'FAIL'}] {name} 采样值均在对应窗口内")
    print(f"  [{'PASS' if not_identity else 'WARN'}] {name} 非恒等于 max（随机性生效）")
    return bool(in_window.all()) and rand_img.shape[:2] == (oh, ow)


def check_combine(base, paths):
    """校验拼接对比图：单元格取最大高/宽、每张图最近邻缩放到单元格
    尺寸（不修改像素值）、2 倍最近邻放大（像素值不变）、图内无标注、
    文件名按行标注方法；与重建期望图全图逐像素比对。"""
    outs = {p: cv2.imread(f"{OUT}/{base}{p}.png") for p in paths}
    cell_h = max(im.shape[0] for im in outs.values())
    cell_w = max(im.shape[1] for im in outs.values())
    cols = math.ceil(math.sqrt(len(paths)))
    rows = math.ceil(len(paths) / cols)

    # 期望文件名：按行标注各格方法（去掉路径开头的 '_'）。
    rows_text = "_".join(
        f"r{r + 1}-" + "-".join(p.lstrip("_") for p in paths[r * cols:(r + 1) * cols])
        for r in range(rows))
    expected_path = f"{OUT}/{base}_combine_{rows_text}.png"
    found = glob.glob(f"{OUT}/{base}_combine*.png")
    name_ok = found == [expected_path]
    print(f"  [{'PASS' if name_ok else 'FAIL'}] {base}_combine 文件名按行标注: "
          f"{found}，期望 [{expected_path}]")

    # 期望拼接图：每张图最近邻缩放到单元格尺寸（每个输出像素都是
    # 原图像素的精确复制，不产生新值）+ 2 倍最近邻放大，与实际全图
    # 逐像素比对（同时覆盖尺寸、格位置与放大不改动像素值）。
    expected = np.zeros((rows * cell_h, cols * cell_w, 3), np.uint8)
    for i, p in enumerate(paths):
        im = outs[p]
        cy, cx = (i // cols) * cell_h, (i % cols) * cell_w
        scaled = cv2.resize(im, (cell_w, cell_h),
                            interpolation=cv2.INTER_NEAREST)
        expected[cy:cy + cell_h, cx:cx + cell_w] = scaled
    expected = cv2.resize(expected, None, fx=2, fy=2,
                          interpolation=cv2.INTER_NEAREST)
    actual = cv2.imread(expected_path)
    ok = actual is not None and np.array_equal(actual, expected)
    detail = f"{actual.shape[:2]}，格 {cell_h * 2}x{cell_w * 2}，{rows} 行 x {cols} 列" \
        if actual is not None else "文件缺失"
    print(f"  [{'PASS' if ok else 'FAIL'}] {base}_combine 内容逐像素一致（{detail}）")
    return name_ok and ok


all_ok = True
with open("config/config.json", encoding="utf-8") as f:
    config = json.load(f)
for filename, stages in config["flows"].items():
    src_path = f"test/{filename}"
    if not os.path.exists(src_path):
        continue  # 键为通配符/"default" 或对应图像不存在时跳过
    base = filename.rsplit(".", 1)[0]
    src = cv2.imread(src_path, cv2.IMREAD_COLOR)
    print(f"{src_path} {src.shape[:2]} 流程 {stages}:")

    # 按阶段串行复算 RunFlow：每阶段以上一阶段"已保存的输出"为输入，
    # 逐算子与 C++ 输出比对（卷积浮点路径允许 ±1 舍入差）。
    paths = [""]  # "" 代表原始输入（不落盘）
    flow_paths = []  # 全部落盘结果路径（用于拼接图校验）
    for stage in stages:
        next_paths = []
        for p in paths:
            parent = cv2.imread(f"{OUT}/{base}{p}.png") if p else src
            for op in stage:
                new_path = f"{p}_{op}"
                actual = cv2.imread(f"{OUT}/{base}{new_path}.png")
                name = f"{base}{new_path}"
                if op.startswith("rand"):
                    # 随机池化输出依赖 C++ 内部随机数序，无法确定性复算，
                    # 由 check_rand 做窗口内采样校验。
                    all_ok &= check_rand(base, new_path, parent, op)
                else:
                    expected = apply_op(op, parent)
                    if op.startswith("sobel"):
                        all_ok &= check_tol(name, expected, actual)
                    else:
                        all_ok &= check(name, expected, actual)
                next_paths.append(new_path)
        flow_paths += next_paths
        paths = next_paths

    all_ok &= check_combine(base, flow_paths)

print("\n结论:", "全部通过" if all_ok else "存在失败项")
