# -*- coding: utf-8 -*-
"""
RAE2822 GCI -- Cp distribution (Case 9: Ma=0.729, AoA=2.31, Re=6.5e6)
三级网格 + NASA 实验数据对比
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 自由流条件 (SU2 dimensional output)
GAMMA = 1.4
R_AIR = 287.058
T_INF = 288.15
A_INF = np.sqrt(GAMMA * R_AIR * T_INF)
MA = 0.729
V_INF = MA * A_INF
MU_INF = 1.716e-5 * (T_INF / 273.15)**1.5 * (273.15 + 110.4) / (T_INF + 110.4)
RE = 6.5e6
RHO_INF = RE * MU_INF / (V_INF * 1.0)
P_INF = RHO_INF * R_AIR * T_INF
Q_INF = 0.5 * RHO_INF * V_INF ** 2

print(f"Freestream: P_inf={P_INF:.1f} Pa, rho_inf={RHO_INF:.6f} kg/m3, V_inf={V_INF:.2f} m/s, Q_inf={Q_INF:.1f} Pa")


def read_airfoil_boundary_order(su2_path):
    """从 SU2 文件读取 AIRFOIL boundary 的边连接, 返回有序节点 ID 列表"""
    edges = []
    in_airfoil = False
    n_marker_elems = 0
    count = 0

    with open(su2_path, 'r') as f:
        for line in f:
            line = line.strip()
            if 'MARKER_TAG= AIRFOIL' in line:
                in_airfoil = True
                continue
            if in_airfoil and line.startswith('MARKER_ELEMS='):
                n_marker_elems = int(line.split('=')[1])
                continue
            if in_airfoil and n_marker_elems > 0:
                parts = line.split()
                if int(parts[0]) == 3:
                    edges.append((int(parts[1]), int(parts[2])))
                count += 1
                if count >= n_marker_elems:
                    break

    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    ordered = [edges[0][0]]
    visited = {edges[0][0]}
    current = edges[0][0]
    for _ in range(len(edges)):
        for nb in adj[current]:
            if nb not in visited:
                ordered.append(nb)
                visited.add(nb)
                current = nb
                break

    return ordered


def read_surface_cp(csv_path, su2_path):
    """从 SU2 surface CSV 读取 Cp, 按 boundary 边连接有序排列后分上下表面"""
    data = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip().strip('"') for n in reader.fieldnames]
        for row in reader:
            pid = int(row['PointID'])
            x = float(row['x'])
            y = float(row['y'])
            rho = float(row['Density'])
            mx = float(row['Momentum_x'])
            my = float(row['Momentum_y'])
            E = float(row['Energy'])
            p = (GAMMA - 1.0) * (E - 0.5 * (mx**2 + my**2) / rho)
            cp = (p - P_INF) / Q_INF
            data[pid] = (x, y, cp)

    ordered_ids = read_airfoil_boundary_order(su2_path)

    x_ordered = np.array([data[pid][0] for pid in ordered_ids if pid in data])
    y_ordered = np.array([data[pid][1] for pid in ordered_ids if pid in data])
    cp_ordered = np.array([data[pid][2] for pid in ordered_ids if pid in data])

    le_idx = np.argmin(x_ordered)

    if y_ordered[1] > y_ordered[-2]:
        x_upper = x_ordered[:le_idx + 1]
        cp_upper = cp_ordered[:le_idx + 1]
        x_lower = x_ordered[le_idx:]
        cp_lower = cp_ordered[le_idx:]
    else:
        x_lower = x_ordered[:le_idx + 1]
        cp_lower = cp_ordered[:le_idx + 1]
        x_upper = x_ordered[le_idx:]
        cp_upper = cp_ordered[le_idx:]

    return x_upper, cp_upper, x_lower, cp_lower


def read_exp_cp(filepath):
    """读取实验 Cp 数据 (NASA GENPLOT 转换格式)"""
    x_all, cp_all = [], []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    x_all.append(float(parts[0]))
                    cp_all.append(float(parts[1]))
                except ValueError:
                    continue

    x_all = np.array(x_all)
    cp_all = np.array(cp_all)

    stag_idx = np.argmin(np.abs(x_all))
    # 实验数据约定: 正 Cp = 吸力 (即 -Cp), 需取反以匹配 CFD 标准 Cp
    cp_all = -cp_all

    x_upper = x_all[:stag_idx + 1]
    cp_upper = cp_all[:stag_idx + 1]
    x_lower = x_all[stag_idx:]
    cp_lower = cp_all[stag_idx:]

    return x_upper, cp_upper, x_lower, cp_lower


# --- 加载 CFD 数据 ---
MESH_DIR = os.path.join(SCRIPT_DIR, '..')

xu_c, cpu_c, xl_c, cpl_c = read_surface_cp(
    os.path.join(SCRIPT_DIR, 'surface_coarse.csv'),
    os.path.join(MESH_DIR, 'RAE2822_coarse.su2'))
xu_m, cpu_m, xl_m, cpl_m = read_surface_cp(
    os.path.join(SCRIPT_DIR, 'surface_medium.csv'),
    os.path.join(MESH_DIR, 'RAE2822_medium.su2'))
xu_f, cpu_f, xl_f, cpl_f = read_surface_cp(
    os.path.join(SCRIPT_DIR, 'surface_fine.csv'),
    os.path.join(MESH_DIR, 'RAE2822_fine.su2'))

# --- 加载实验数据 ---
EXP_FILE = os.path.join(SCRIPT_DIR, '..', '..', 'exp', 'cp_case9_exp.dat')
xe_u, cpe_u, xe_l, cpe_l = read_exp_cp(EXP_FILE)

# --- 打印统计 ---
print("Grid convergence summary:")
print(f"  Coarse  (41k):  {len(xu_c)+len(xl_c)} surface points")
print(f"  Medium  (82k):  {len(xu_m)+len(xl_m)} surface points")
print(f"  Fine    (158k): {len(xu_f)+len(xl_f)} surface points")
print(f"  Exp:            {len(xe_u)+len(xe_l)} points (upper {len(xe_u)}, lower {len(xe_l)})")

# --- 绘制 Cp 分布 ---
fig, ax = plt.subplots(figsize=(8, 5.5))

# 实验数据
ax.plot(xe_u, cpe_u, 'o', mfc='none', mec='red', mew=1.2, ms=5,
        label='Exp. (Cook et al., 1979)', zorder=5)
ax.plot(xe_l, cpe_l, 'o', mfc='none', mec='red', mew=1.2, ms=5)

# CFD: 三级网格
ax.plot(xu_c, cpu_c, '--', color='#7EB0D5', lw=1.5, label='Coarse (41k)')
ax.plot(xl_c, cpl_c, '--', color='#7EB0D5', lw=1.5)

ax.plot(xu_m, cpu_m, '-.', color='#2166AC', lw=1.5, label='Medium (82k)')
ax.plot(xl_m, cpl_m, '-.', color='#2166AC', lw=1.5)

ax.plot(xu_f, cpu_f, '-', color='#08306B', lw=2.0, label='Fine (158k)')
ax.plot(xl_f, cpl_f, '-', color='#08306B', lw=2.0)

ax.invert_yaxis()
ax.set_xlabel(r'$x/c$', fontsize=13)
ax.set_ylabel(r'$C_p$', fontsize=13)
ax.set_title(r'RAE2822 Case 9 ($Ma=0.729,\ \alpha=2.31°,\ Re=6.5\times10^6$)',
             fontsize=11)
ax.legend(fontsize=10, loc='lower right')
ax.tick_params(labelsize=11)
ax.grid(True, ls=':', alpha=0.4)

plt.tight_layout()
out_path = os.path.join(SCRIPT_DIR, 'cp_gci.png')
fig.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {out_path}")
