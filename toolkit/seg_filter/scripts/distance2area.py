import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import struct

# 路径基于脚本自身位置解析，避免从任意工作目录运行时找不到 ../table
_script_dir = Path(__file__).resolve().parent
project_distance_table_csv = (_script_dir / "../table/project_distance_table.csv").resolve()
project_area_table_csv = (_script_dir / "../table/project_area_table.csv").resolve()
project_area_table_bin = (_script_dir / "../table/project_area_table.bin").resolve()
project_area_hot_table = (_script_dir / "../table/project_area_hot_table.png").resolve()

# 投影面积表 bin 格式协议（见 README.md）：
# 头部 = 魔数 'JORP' + 版本 + 宽度 + 高度（uint32 小端，16 字节），
# 随后是 row_ave_area（height 个 float32 小端，每行平均投影面积，
#   行内含无效像素时该值为 +inf），
# 载荷 = 投影面积表 float32 小端、行主序（height 行 × width 列），
#   无效像素存 IEEE 754 +inf。
# 版本号标识载荷格式；dtype/布局变更必须升版本，读写两端共用以下常量。
_AREA_BIN_MAGIC = b"JORP"
_AREA_BIN_VERSION = 4
_AREA_BIN_DTYPE = "<f4"


def compute_row_ave_area(area_table):
    """计算每行平均投影面积，返回长度=行数(高)的 float32 数组。

    行内包含无效像素（+inf）时，该行均值直接写 inf；全部有效时才
    计算有效像素的平均值。
    """
    rows = area_table.shape[0]
    row_ave = np.full(rows, np.inf, dtype=np.float32)
    for r in range(rows):
        vals = area_table[r]
        if np.isfinite(vals).all():
            row_ave[r] = vals.mean()
    return row_ave


def _parse_point(cell):
    """解析单个单元格为 (x, y) 投影点。

    投影点格式为 [x|y]（x 横向距离，y 纵向距离），无效像素为 [inf|inf]。
    兼容不带括号的 inf 写法，返回 (inf, inf)。
    """
    parts = cell.strip("[]").split("|")
    if len(parts) == 1:
        v = float(parts[0])
        if not np.isfinite(v):
            return (np.inf, np.inf)
        raise ValueError(f"单元格 {cell!r} 是单个数值，不是有效的 [x|y] 投影点")
    if len(parts) != 2:
        raise ValueError(f"单元格 {cell!r} 不是有效的 [x|y] 格式")
    return (float(parts[0]), float(parts[1]))


def load_distance_table(csv_path):
    """从投影距离表 CSV 读取每像素的投影点坐标。

    投影距离是像素在投影平面上的投影点相对光心的坐标 [x|y]：
    x 为横向距离，y 为纵向距离，与投影表格式一致（无效像素为 [inf|inf]）。
    返回 shape=(rows, cols, 2) 的 float 数组，无效像素为 [inf, inf]。
    """
    table = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            cells = [c.strip() for c in line.split(",") if c.strip()]
            if not cells:
                continue
            try:
                pts = [_parse_point(c) for c in cells]
            except ValueError as e:
                raise ValueError(f"csv 第 {line_no} 行存在无法解析的数值: {e}") from e
            table.append(np.asarray(pts, dtype=float))
    if not table:
        raise ValueError(f"距离表为空: {csv_path}")
    if len({row.shape[0] for row in table}) != 1:
        raise ValueError("距离表每行列数不一致")
    return np.array(table)


def compute_projected_area(coord_table):
    """按中心差分雅可比行列式计算每像素的投影面积（像素真实脚印）。

    像素 (i, j) 的投影面积 = 投影映射局部雅可比行列式的绝对值，雅可比
    用四个边邻像素的投影点做中心差分估计：

        dx/di = (x_S - x_N) / 2    dx/dj = (x_E - x_W) / 2
        dy/di = (y_S - y_N) / 2    dy/dj = (y_E - y_W) / 2
        面积 = |dx/di * dy/dj - dx/dj * dy/di|

    数组边界缺少的边邻像素用对侧边邻像素点对称镜像补全（镜像中心为
    中间像素的投影点，即 2c - 对侧；与原角点的「对角镜像」同为点对称
    操作，仅镜像对象由对角点改为边邻点——中心差分只消费边邻点，对任
    意局部仿射映射精确）：
    - 边像素缺一个边邻：顶行用下邻、底行用上邻、左列用右邻、
      右列用左邻镜像补全；
    - 角像素缺两个边邻：两个方向各自用对侧边邻点对称补全。

    自身、边邻像素或镜像源像素无效（inf）时，投影面积记为 inf。
    返回 shape=(rows, cols) 的 float 数组。
    """
    rows, cols, _ = coord_table.shape
    i_all = np.arange(rows)[:, None]
    j_all = np.arange(cols)[None, :]

    def grab(di, dj):
        """取 (i+di, j+dj) 处的投影点，越界时取边界值。"""
        return coord_table[np.clip(i_all + di, 0, rows - 1),
                           np.clip(j_all + dj, 0, cols - 1)]

    n_raw, s_raw = grab(-1, 0), grab(1, 0)
    w_raw, e_raw = grab(0, -1), grab(0, 1)

    # inf 坐标参与镜像减法会产生 nan 与 RuntimeWarning，无效值随后被掩码剔除
    with np.errstate(invalid="ignore"):
        # 出界边邻用对侧边邻点对称镜像补全（2c - 对侧）；
        # 镜像源取越界方向的对侧（边行/列处必在界内）
        n = np.where((i_all == 0)[..., None], 2.0 * coord_table - s_raw, n_raw)
        s = np.where((i_all == rows - 1)[..., None], 2.0 * coord_table - n_raw, s_raw)
        w = np.where((j_all == 0)[..., None], 2.0 * coord_table - e_raw, w_raw)
        e = np.where((j_all == cols - 1)[..., None], 2.0 * coord_table - w_raw, e_raw)

        # 中心差分雅可比行列式: |det J| = |dx/di*dy/dj - dx/dj*dy/di|
        dx_di = (s[..., 0] - n[..., 0]) / 2.0
        dy_di = (s[..., 1] - n[..., 1]) / 2.0
        dx_dj = (e[..., 0] - w[..., 0]) / 2.0
        dy_dj = (e[..., 1] - w[..., 1]) / 2.0
        area = np.abs(dx_di * dy_dj - dx_dj * dy_di)

    valid = (np.isfinite(coord_table).all(axis=-1)
             & np.isfinite(n).all(axis=-1) & np.isfinite(s).all(axis=-1)
             & np.isfinite(w).all(axis=-1) & np.isfinite(e).all(axis=-1))
    return np.where(valid, area, np.inf)


def save_area_table(area_table, csv_path):
    """将投影面积表保存为 CSV。

    格式与投影表一致：每行 320 列、每格 [value]（面积标量），
    无效像素保存为 [inf]。area_table 为 shape=(rows, cols) 的 float 数组。
    """
    with open(csv_path, "w", encoding="utf-8") as f:
        for row in area_table:
            f.write(",".join(f"[{v}]" for v in row) + "\n")


def save_area_table_bin(area_table, bin_path):
    """将投影面积表保存为二进制 bin 文件（见 README.md 的格式协议）。

    头部 16 字节：魔数 'JORP' + 版本 + 宽度 + 高度（uint32 小端）；
    随后 row_ave_area：height 个 float32 小端，每行平均投影面积
      （行内含无效像素时该值为 +inf，见 compute_row_ave_area）；
    载荷：float32 小端、行主序，无效像素（inf）存 IEEE 754 +inf。
    area_table 为 shape=(rows, cols) 的 float 数组。
    """
    rows, cols = area_table.shape
    header = struct.pack("<4sIII", _AREA_BIN_MAGIC, _AREA_BIN_VERSION, cols, rows)
    row_ave = compute_row_ave_area(area_table).astype(_AREA_BIN_DTYPE)
    payload = np.ascontiguousarray(area_table, dtype=_AREA_BIN_DTYPE)
    with open(bin_path, "wb") as f:
        f.write(header)
        f.write(row_ave.tobytes(order="C"))
        f.write(payload.tobytes(order="C"))


def load_area_table_bin(bin_path, return_row_ave=False):
    """读取投影面积表 bin 并校验头部（魔数/版本/宽高）。

    返回 shape=(height, width) 的 float32 数组，无效像素为 +inf。
    return_row_ave=True 时返回 (area, row_ave_area)，其中 row_ave_area
    为 length=height 的 float32 数组（每行平均投影面积，行含无效像素
    时为 +inf）。
    """
    with open(bin_path, "rb") as f:
        header = f.read(16)
    magic, version, cols, rows = struct.unpack("<4sIII", header)
    if magic != _AREA_BIN_MAGIC:
        raise ValueError(f"bin 魔数错误: {magic!r} != {_AREA_BIN_MAGIC!r}")
    if version != _AREA_BIN_VERSION:
        raise ValueError(f"bin 版本不支持: {version} != {_AREA_BIN_VERSION}")
    row_ave = np.fromfile(bin_path, dtype=_AREA_BIN_DTYPE, offset=16, count=rows)
    if row_ave.size != rows:
        raise ValueError(f"bin 行平均面积长度不符: {row_ave.size} != {rows}")
    data = np.fromfile(bin_path, dtype=_AREA_BIN_DTYPE, offset=16 + rows * 4)
    if data.size != rows * cols:
        raise ValueError(f"bin 数据长度不符: {data.size} != {rows * cols} ({rows}x{cols})")
    area = data.reshape(rows, cols)
    if return_row_ave:
        return area, row_ave
    return area


def save_area_hot_map(area_table, png_path):
    """根据投影面积表生成 plasma 热力图并保存为 PNG。

    输出图像与投影表同分辨率：每像素对应表格一格，不绘制坐标轴。
    面积动态范围大（随距离平方增长），先 log10 归一化再映射到 plasma
    色带；无效像素（inf）用热力最高的颜色（plasma 顶端亮黄色）表示。
    area_table 为 shape=(rows, cols) 的 float 数组。
    """
    with np.errstate(divide="ignore"):
        log_area = np.log10(area_table)      # inf -> inf, 0 -> -inf
    finite = np.isfinite(log_area)
    if not finite.any():
        raise ValueError("投影面积表没有有效像素")
    vmin = log_area[finite].min()
    vmax = log_area[finite].max()
    log_area[~finite & np.isfinite(area_table)] = vmin   # 面积<=0 用最低热度
    norm = np.clip((log_area - vmin) / (vmax - vmin), 0.0, 1.0)
    norm[np.isinf(area_table)] = 1.0         # inf 像素用热力最高的颜色
    rgb = plt.cm.plasma(norm)                # (rows, cols, 4)
    plt.imsave(png_path, rgb)


if __name__ == "__main__":
    dist = load_distance_table(project_distance_table_csv)
    area = compute_projected_area(dist)
    save_area_table(area, project_area_table_csv)
    save_area_table_bin(area, project_area_table_bin)
    save_area_hot_map(area, project_area_hot_table)
    print(f"投影距离表: {project_distance_table_csv}")
    print(f"投影面积表: {project_area_table_csv}")
    print(f"投影面积表(bin): {project_area_table_bin}")
    print(f"投影面积热力图: {project_area_hot_table}")
    print(f"有效像素: {int(np.isfinite(area).sum())}, 无效像素: {int(np.isinf(area).sum())}")
