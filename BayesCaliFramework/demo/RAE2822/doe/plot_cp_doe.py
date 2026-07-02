# -*- coding: utf-8 -*-
"""
RAE2822 DOE — 600 组 SST 参数扰动 Cp 分布 vs 实验数据
EUROVAL corrected conditions: Ma=0.734, AoA=2.79, Re=6.5e6
蓝色透明线: 收敛的 DOE 结果 (按 history 残差过滤)
红色空心圆: 实验数据 (Cook et al., 1979)
"""

import os
import csv
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
MESH_DIR = os.path.join(SCRIPT_DIR, '..', 'mesh')

# EUROVAL 修正自由流条件
GAMMA = 1.4
R_AIR = 287.058
T_INF = 288.15
A_INF = np.sqrt(GAMMA * R_AIR * T_INF)
MA = 0.734
V_INF = MA * A_INF
MU_INF = 1.716e-5 * (T_INF / 273.15)**1.5 * (273.15 + 110.4) / (T_INF + 110.4)
RE = 6.5e6
RHO_INF = RE * MU_INF / (V_INF * 1.0)
P_INF = RHO_INF * R_AIR * T_INF
Q_INF = 0.5 * RHO_INF * V_INF ** 2

# 收敛过滤阈值
RMS_THRESHOLD = -3.2
MIN_ITERS = 500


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


def read_surface_cp(csv_path, ordered_ids):
    """从 SU2 surface CSV 读取 Cp, 用预计算的有序节点分上下表面"""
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
    """读取实验 Cp 数据"""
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
    cp_all = -np.array(cp_all)

    stag_idx = np.argmin(np.abs(x_all))
    x_upper = x_all[:stag_idx + 1]
    cp_upper = cp_all[:stag_idx + 1]
    x_lower = x_all[stag_idx:]
    cp_lower = cp_all[stag_idx:]
    return x_upper, cp_upper, x_lower, cp_lower


def check_convergence(history_path, rms_threshold=RMS_THRESHOLD,
                      min_iters=MIN_ITERS):
    """检查 history CSV 最终残差和迭代次数是否达标"""
    try:
        with open(history_path, 'r') as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [n.strip().strip('"') for n in reader.fieldnames]
            rows = list(reader)
        if not rows:
            return False
        last = rows[-1]
        rms = float(last.get('rms[Rho]', last.get('RMS_DENSITY', 0)))
        return rms <= rms_threshold and len(rows) >= min_iters
    except Exception:
        return False


# --- 预读网格边界顺序 (只需一次) ---
su2_path = os.path.join(MESH_DIR, 'RAE2822_fine.su2')
print("Reading mesh boundary order...")
ordered_ids = read_airfoil_boundary_order(su2_path)
print(f"  {len(ordered_ids)} boundary nodes")

# --- 加载实验数据 ---
EXP_FILE = os.path.join(SCRIPT_DIR, '..', 'exp', 'cp_case9_exp.dat')
xe_u, cpe_u, xe_l, cpe_l = read_exp_cp(EXP_FILE)

# --- 加载 DOE 结果, 按收敛性过滤 ---
surface_files = sorted(glob.glob(os.path.join(RESULTS_DIR, 'surface_*.csv')))
print(f"Found {len(surface_files)} DOE surface files")

# 过滤: 检查对应 history 文件的残差
converged_files = []
skipped = 0
for sf in surface_files:
    tag = os.path.basename(sf).replace('surface_', '').replace('.csv', '')
    hf = os.path.join(RESULTS_DIR, f'history_{tag}.csv')
    if check_convergence(hf):
        converged_files.append(sf)
    else:
        skipped += 1

print(f"Converged (rms <= {RMS_THRESHOLD}, iters >= {MIN_ITERS}): {len(converged_files)}")
print(f"Filtered out: {skipped}")

fig, ax = plt.subplots(figsize=(8, 5.5))

for i, sf in enumerate(converged_files):
    try:
        xu, cpu, xl, cpl = read_surface_cp(sf, ordered_ids)
        ax.plot(xu, cpu, '-', color='#2166AC', lw=0.3, alpha=0.08)
        ax.plot(xl, cpl, '-', color='#2166AC', lw=0.3, alpha=0.08)
    except Exception as e:
        print(f"  [WARN] {os.path.basename(sf)}: {e}")
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(converged_files)}")

# 实验数据 (画在最上层)
ax.plot(xe_u, cpe_u, 'o', mfc='none', mec='red', mew=1.2, ms=5,
        label='Exp. (Cook et al., 1979)', zorder=10)
ax.plot(xe_l, cpe_l, 'o', mfc='none', mec='red', mew=1.2, ms=5, zorder=10)

# 虚拟线用于图例
ax.plot([], [], '-', color='#2166AC', lw=1.5, alpha=0.5,
        label=f'SST DOE ({len(converged_files)}/{len(surface_files)} converged)')

ax.invert_yaxis()
ax.set_xlabel(r'$x/c$', fontsize=13)
ax.set_ylabel(r'$C_p$', fontsize=13)
ax.set_title(r'RAE2822 Case 9 ($Ma=0.734,\ \alpha=2.79°,\ Re=6.5\times10^6$)',
             fontsize=11)
ax.legend(fontsize=10, loc='lower right')
ax.tick_params(labelsize=11)
ax.grid(True, ls=':', alpha=0.4)

plt.tight_layout()
out_path = os.path.join(SCRIPT_DIR, 'cp_doe_envelope.png')
fig.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {out_path}")
