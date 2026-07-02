"""
RAE2822 C-block 结构化网格生成器 v2

改进:
  - 读取 DAFoam 格式的 PS/SS 分离坐标
  - 用 scipy 样条插值 + 几何级数加密 (替代 pyspline)
  - 钝尾缘闭合处理
  - 三级网格: coarse / medium / fine

输出 SU2 格式, boundary markers: AIRFOIL, FARFIELD
"""

import os
import time
import numpy as np
from scipy.interpolate import splprep, splev
import gmsh


# ============================================================
# 网格参数配置
# ============================================================

# 三级网格: 调整表面加密参数 + 法向层数
MESH_LEVELS = {
    "coarse": {
        # 表面加密
        "dX1": 0.00125,
        "Alpha1": 1.15,
        "dX2": 2.5e-4,
        "Alpha2": 1.15,
        "dXMax": 0.0075,
        "NpTE": 7,
        # 法向
        "n_volume": 97,
        "n_wake": 50,
    },
    "medium": {
        "dX1": 0.000625,
        "Alpha1": 1.1,
        "dX2": 1.25e-4,
        "Alpha2": 1.1,
        "dXMax": 0.005,
        "NpTE": 9,
        "n_volume": 129,
        "n_wake": 70,
    },
    "fine": {
        "dX1": 0.0003,
        "Alpha1": 1.08,
        "dX2": 6e-5,
        "Alpha2": 1.08,
        "dXMax": 0.003,
        "NpTE": 11,
        "n_volume": 161,
        "n_wake": 90,
    },
}

# 域几何
INLET_RADIUS = 30.0
DOWNSTREAM_DISTANCE = 30.0
LE_SPLIT_X = 0.05

# 壁面层
FIRST_CELL_THICKNESS = 1e-5
TE_CELL_THICKNESS = 1e-2


# ============================================================
# 翼型表面加密 (DAFoam 方法, scipy 替代 pyspline)
# ============================================================

def read_profile(filepath):
    """读取 DAFoam 格式的单面翼型坐标 (x, y), LE→TE"""
    x_list, y_list = [], []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    x_list.append(float(parts[0]))
                    y_list.append(float(parts[1]))
                except ValueError:
                    continue
    return np.array(x_list), np.array(y_list)


def compute_arc_length(x, y):
    """计算累积弧长参数"""
    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)
    s = np.concatenate([[0], np.cumsum(ds)])
    return s


def build_stretching_distribution(total_length, dX1, Alpha1, dX2, Alpha2, dXMax):
    """DAFoam 风格: LE端拉伸 + 中间等距 + TE端拉伸

    Returns: 一维数组, 从 0 到 total_length 的分布点
    """
    # LE 端: 几何级数拉伸
    nStretch1 = 0
    tmp = dX1
    for i in range(1000):
        if tmp > dXMax:
            nStretch1 = i
            break
        tmp *= Alpha1
    else:
        nStretch1 = 1000

    # TE 端: 几何级数拉伸
    nStretch2 = 0
    tmp = dX2
    for i in range(1000):
        if tmp > dXMax:
            nStretch2 = i
            break
        tmp *= Alpha2
    else:
        nStretch2 = 1000

    # 计算拉伸段占的长度
    len1 = sum(dX1 * Alpha1**i for i in range(nStretch1))
    len2 = sum(dX2 * Alpha2**i for i in range(nStretch2))
    lenConst = total_length - len1 - len2

    if lenConst < 0:
        # 拉伸段已超过总长, 减少常数段
        # 简单处理: 只用拉伸, 不加常数段
        nXConst = 0
        # 重新计算使总和=total_length
        scale = total_length / (len1 + len2)
        len1 *= scale
        len2 *= scale
    else:
        nXConst = max(1, int(lenConst / dXMax))
        dXMax = lenConst / nXConst  # 微调使三段精确拼合

    # 组装分布点
    pts = [0.0]

    # LE 拉伸段
    tmp = dX1
    for i in range(nStretch1):
        pts.append(pts[-1] + tmp)
        tmp *= Alpha1

    # 等距段
    for i in range(nXConst):
        pts.append(pts[-1] + dXMax)

    # TE 拉伸段 (从粗到细, 所以反向)
    tmp = dX2 * Alpha2**(nStretch2 - 1)
    for i in range(nStretch2):
        pts.append(pts[-1] + tmp)
        tmp /= Alpha2

    return np.array(pts)


def refine_surface(x_raw, y_raw, dX1, Alpha1, dX2, Alpha2, dXMax):
    """用 scipy 样条插值 + DAFoam 拉伸分布加密单面翼型

    Parameters
    ----------
    x_raw, y_raw : 原始坐标 (LE→TE)

    Returns
    -------
    x_new, y_new : 加密后的坐标 (LE→TE)
    """
    # 计算弧长参数化
    s_raw = compute_arc_length(x_raw, y_raw)
    total_length = s_raw[-1]

    # 构建拉伸分布 (弧长空间)
    s_new = build_stretching_distribution(total_length, dX1, Alpha1, dX2, Alpha2, dXMax)

    # 归一化到 [0, 1] 用于 splev
    s_raw_norm = s_raw / total_length
    s_new_norm = s_new / s_new[-1]  # 确保 [0, 1]
    s_new_norm = np.clip(s_new_norm, 0, 1)

    # scipy 参数化样条
    tck, u = splprep([x_raw, y_raw], u=s_raw_norm, s=0, k=3)
    x_new, y_new = splev(s_new_norm, tck)

    return np.array(x_new), np.array(y_new)


def build_airfoil_contour(ps_file, ss_file, params):
    """构建完整翼型轮廓 (Selig 格式: SS_reversed + PS + TE closure)

    Returns
    -------
    points : list of [x, y], 从上表面TE → LE → 下表面TE (含钝尾缘闭合)
    """
    dX1 = params["dX1"]
    Alpha1 = params["Alpha1"]
    dX2 = params["dX2"]
    Alpha2 = params["Alpha2"]
    dXMax = params["dXMax"]
    NpTE = params["NpTE"]

    # 读取 PS (lower, LE→TE) 和 SS (upper, LE→TE)
    x_ps, y_ps = read_profile(ps_file)
    x_ss, y_ss = read_profile(ss_file)

    # 样条加密
    x_ps_ref, y_ps_ref = refine_surface(x_ps, y_ps, dX1, Alpha1, dX2, Alpha2, dXMax)
    x_ss_ref, y_ss_ref = refine_surface(x_ss, y_ss, dX1, Alpha1, dX2, Alpha2, dXMax)

    # SS 反转: TE→LE
    x_ss_flip = x_ss_ref[::-1]
    y_ss_flip = y_ss_ref[::-1]

    # 组合: SS(TE→LE) + PS(LE→TE), 跳过PS首点(LE重复)
    x_all = np.concatenate([x_ss_flip, x_ps_ref[1:]])
    y_all = np.concatenate([y_ss_flip, y_ps_ref[1:]])

    # 钝尾缘闭合: 从 PS 尾端到 SS 尾端线性插值
    if NpTE > 0:
        te_y = np.linspace(y_all[-1], y_all[0], NpTE + 2)[1:-1]  # 不含端点
        te_x = np.full_like(te_y, x_all[-1])  # x 保持尾缘 x
        x_all = np.concatenate([x_all, te_x])
        y_all = np.concatenate([y_all, te_y])

    # 统计
    n_ss = len(x_ss_ref)
    n_ps = len(x_ps_ref) - 1  # 去掉LE重复
    print(f"  Surface points: SS={n_ss}, PS={n_ps}, TE={NpTE}, Total={len(x_all)}")

    # 转为 list of [x, y]
    points = [[x_all[i], y_all[i]] for i in range(len(x_all))]
    return points


# ============================================================
# 网格生成 (gmsh C-block, 与 v1 相同的拓扑)
# ============================================================

def generate_mesh(airfoil_points, level_name, level_params, output_dir):
    """生成单级 C-block 结构化网格"""
    n_volume = level_params["n_volume"]
    n_wake = level_params["n_wake"]

    chord = 1.0
    le_split = LE_SPLIT_X * chord
    r_inlet = INLET_RADIUS * chord
    downstream = DOWNSTREAM_DISTANCE * chord
    first_layer = FIRST_CELL_THICKNESS * chord
    te_thickness = TE_CELL_THICKNESS * chord

    # 将翼型分成三段: upper (TE→split), leading_edge (split→LE→split), lower (split→TE)
    af_upper_pts = []
    af_le_pts = []
    af_lower_pts = []

    upper_phase = True
    le_phase = False
    lower_phase = False
    passed_le = False

    for pt in airfoil_points:
        x, y = pt[0] * chord, pt[1] * chord

        if upper_phase:
            af_upper_pts.append([x, y, 0])
            if x <= le_split:
                le_phase = True
                upper_phase = False

        elif le_phase:
            af_le_pts.append([x, y, 0])
            if x <= 1e-8:
                passed_le = True
            if passed_le and x >= le_split:
                lower_phase = True
                le_phase = False

        elif lower_phase:
            af_lower_pts.append([x, y, 0])

    n_upper = len(af_upper_pts)
    n_le = len(af_le_pts) + 2  # +2 for shared endpoints
    n_lower = len(af_lower_pts)
    print(f"  Topology split: upper={n_upper}, LE={n_le}, lower={n_lower}")

    gmsh.initialize()
    gmsh.model.add(f"RAE2822_{level_name}")
    gmsh.option.setNumber("General.Terminal", 0)

    model = gmsh.model.geo

    # ---- 创建翼型点和样条 ----
    upper_gpoints = [model.addPoint(x, y, z) for x, y, z in af_upper_pts]
    le_gpoints = [model.addPoint(x, y, z) for x, y, z in af_le_pts]
    lower_gpoints = [model.addPoint(x, y, z) for x, y, z in af_lower_pts]

    af_te_point = upper_gpoints[0]
    af_top_point = upper_gpoints[-1]
    af_bottom_point = le_gpoints[-1]

    le_gpoints[0] = af_top_point
    le_gpoints[-1] = af_bottom_point

    lower_gpoints[0] = af_bottom_point
    lower_gpoints[-1] = af_te_point

    # 用 Polyline 而非 BSpline (点已经过样条加密, 无需二次插值)
    af_upper = model.addPolyline(upper_gpoints)
    af_le = model.addPolyline(le_gpoints)
    af_lower = model.addPolyline(lower_gpoints)

    # ---- 外边界点 ----
    center_point = model.addPoint(le_split, 0, 0)
    inlet_top = model.addPoint(le_split, r_inlet, 0)
    inlet_bottom = model.addPoint(le_split, -r_inlet, 0)
    top_te = model.addPoint(af_upper_pts[0][0], r_inlet, 0)
    bottom_te = model.addPoint(af_upper_pts[0][0], -r_inlet, 0)
    wake_top = model.addPoint(downstream, r_inlet, 0)
    wake_center = model.addPoint(downstream, 0, 0)
    wake_bottom = model.addPoint(downstream, -r_inlet, 0)

    # ---- 外边界线 ----
    front_line = model.addCircleArc(inlet_top, center_point, inlet_bottom)

    afTop_inletTop = model.addLine(af_top_point, inlet_top)
    inletBottom_afBottom = model.addLine(inlet_bottom, af_bottom_point)
    topTe_afTe = model.addLine(top_te, af_te_point)
    afTe_bottomTe = model.addLine(af_te_point, bottom_te)

    top_line = model.addLine(top_te, inlet_top)
    bottom_line = model.addLine(inlet_bottom, bottom_te)

    center_wake = model.addLine(af_te_point, wake_center)
    top_wake_line = model.addLine(wake_top, top_te)
    bottom_wake_line = model.addLine(bottom_te, wake_bottom)

    outlet_top = model.addLine(wake_center, wake_top)
    outlet_bottom = model.addLine(wake_bottom, wake_center)

    # ---- 5个面 ----
    inlet_loop = model.addCurveLoop([front_line, inletBottom_afBottom, -af_le, afTop_inletTop])
    inlet_section = model.addPlaneSurface([inlet_loop])

    top_loop = model.addCurveLoop([-af_upper, -afTop_inletTop, top_line, -topTe_afTe])
    top_section = model.addPlaneSurface([top_loop])

    bottom_loop = model.addCurveLoop([-inletBottom_afBottom, -af_lower, -afTe_bottomTe, bottom_line])
    bottom_section = model.addPlaneSurface([bottom_loop])

    top_wake_loop = model.addCurveLoop([topTe_afTe, center_wake, outlet_top, top_wake_line])
    top_wake_section = model.addPlaneSurface([top_wake_loop])

    bottom_wake_loop = model.addCurveLoop([-center_wake, outlet_bottom, bottom_wake_line, afTe_bottomTe])
    bottom_wake_section = model.addPlaneSurface([bottom_wake_loop])

    # ---- Transfinite 参数 ----
    boundary_growth = 1.0 / np.exp(np.log(first_layer) / (n_volume - 1))
    te_growth = (te_thickness / 0.1) ** (1.0 / (n_upper - 1)) if n_upper > 1 else 1.0
    wake_growth = 1.0 / np.exp(np.log(te_thickness) / (n_wake - 1))

    # Inlet section
    model.mesh.setTransfiniteCurve(front_line, n_le, "Bump", coef=-0.1)
    model.mesh.setTransfiniteCurve(af_le, n_le)
    model.mesh.setTransfiniteCurve(afTop_inletTop, n_volume, "Progression", boundary_growth)
    model.mesh.setTransfiniteCurve(inletBottom_afBottom, n_volume, "Progression", -boundary_growth)
    model.mesh.setTransfiniteSurface(inlet_section)
    model.mesh.setRecombine(2, inlet_section)

    # Top section
    model.mesh.setTransfiniteCurve(topTe_afTe, n_volume, "Progression", -boundary_growth)
    model.mesh.setTransfiniteCurve(af_upper, n_upper, "Progression", -te_growth)
    model.mesh.setTransfiniteCurve(top_line, n_upper, "Progression", -te_growth)
    model.mesh.setTransfiniteSurface(top_section)
    model.mesh.setRecombine(2, top_section)

    # Bottom section
    model.mesh.setTransfiniteCurve(afTe_bottomTe, n_volume, "Progression", boundary_growth)
    model.mesh.setTransfiniteCurve(af_lower, n_lower, "Progression", te_growth)
    model.mesh.setTransfiniteCurve(bottom_line, n_lower, "Progression", -te_growth)
    model.mesh.setTransfiniteSurface(bottom_section)
    model.mesh.setRecombine(2, bottom_section)

    # Top wake section
    model.mesh.setTransfiniteCurve(top_wake_line, n_wake, "Progression", -wake_growth)
    model.mesh.setTransfiniteCurve(center_wake, n_wake, "Progression", wake_growth)
    model.mesh.setTransfiniteCurve(outlet_top, n_volume, "Progression", boundary_growth)
    model.mesh.setTransfiniteSurface(top_wake_section)
    model.mesh.setRecombine(2, top_wake_section)

    # Bottom wake section
    model.mesh.setTransfiniteCurve(bottom_wake_line, n_wake, "Progression", wake_growth)
    model.mesh.setTransfiniteCurve(outlet_bottom, n_volume, "Progression", -boundary_growth)
    model.mesh.setTransfiniteSurface(bottom_wake_section)
    model.mesh.setRecombine(2, bottom_wake_section)

    # ---- Physical groups ----
    model.addPhysicalGroup(1, [af_upper, af_le, af_lower], name="AIRFOIL")
    model.addPhysicalGroup(1, [
        front_line,
        top_line, top_wake_line, outlet_top,
        outlet_bottom, bottom_wake_line, bottom_line
    ], name="FARFIELD")
    model.addPhysicalGroup(2, [
        inlet_section, top_section, bottom_section,
        top_wake_section, bottom_wake_section
    ], name="FLOWDOMAIN")

    model.synchronize()
    gmsh.model.mesh.generate(2)

    output_file = os.path.join(output_dir, f"RAE2822_{level_name}.su2")
    gmsh.write(output_file)
    gmsh.finalize()

    _remove_flowdomain_marker(output_file)
    _print_mesh_stats(output_file, level_name)

    return output_file


def _remove_flowdomain_marker(filepath):
    """移除 SU2 文件中的 FLOWDOMAIN marker"""
    temp_path = filepath + ".tmp"
    with open(filepath, 'r') as f:
        lines = f.readlines()

    out_lines = []
    skip = False
    nmark_idx = None
    for line in lines:
        if line.strip().startswith("NMARK="):
            nmark_idx = len(out_lines)
        if "MARKER_TAG= FLOWDOMAIN" in line or "MARKER_TAG= FlowDomain" in line:
            skip = True
            continue
        if skip:
            if line.strip().startswith("MARKER_ELEMS="):
                continue
            if line.strip().startswith("MARKER_TAG="):
                skip = False
                out_lines.append(line)
                continue
            continue
        out_lines.append(line)

    if nmark_idx is not None:
        actual_nmark = sum(1 for l in out_lines if "MARKER_TAG=" in l)
        out_lines[nmark_idx] = f"NMARK= {actual_nmark}\n"

    with open(temp_path, 'w') as f:
        f.writelines(out_lines)
    time.sleep(0.05)
    os.replace(temp_path, filepath)


def _print_mesh_stats(filepath, level_name):
    """打印网格统计信息"""
    n_nodes = 0
    n_elems = 0
    markers = {}
    current_marker = None

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith("NPOIN="):
                n_nodes = int(line.split("=")[1].strip())
            elif line.startswith("NELEM="):
                n_elems = int(line.split("=")[1].strip())
            elif line.startswith("MARKER_TAG="):
                current_marker = line.split("=")[1].strip()
            elif line.startswith("MARKER_ELEMS=") and current_marker:
                markers[current_marker] = int(line.split("=")[1].strip())
                current_marker = None

    print(f"\n{'='*50}")
    print(f"  {level_name.upper()} mesh")
    print(f"{'='*50}")
    print(f"  Nodes:    {n_nodes}")
    print(f"  Elements: {n_elems}")
    for mk, ct in markers.items():
        print(f"  {mk}: {ct} boundary edges")
    print(f"  File: {filepath}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    geo_dir = os.path.join(script_dir, "RAE2822_Geo")
    ps_file = os.path.join(geo_dir, "rae2822_ps.txt")
    ss_file = os.path.join(geo_dir, "rae2822_ss.txt")

    print("RAE2822 mesh generator v2 (DAFoam-style surface refinement + gmsh C-block)")
    print(f"  PS profile: {ps_file}")
    print(f"  SS profile: {ss_file}")

    for level_name, params in MESH_LEVELS.items():
        print(f"\n--- Generating {level_name} mesh ---")
        points = build_airfoil_contour(ps_file, ss_file, params)
        generate_mesh(points, level_name, params, script_dir)

    print("\nDone! Generated meshes:")
    for level_name in MESH_LEVELS:
        print(f"  RAE2822_{level_name}.su2")
