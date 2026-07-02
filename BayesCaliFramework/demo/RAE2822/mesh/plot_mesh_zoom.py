"""
RAE2822 三级网格局部放大对比图 (1x3)
显示前缘附近区域, 让三套网格的疏密差异一目了然

风格沿用 AxiBump/mesh/validation/plot_mesh_zoom.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path


def read_su2_mesh(filepath):
    """从 SU2 文件读取节点坐标和单元连接 (2D quad/tri)

    Returns
    -------
    nodes : ndarray, shape (n_nodes, 2)
    elements : list of list of int
        每个元素是节点索引列表
    """
    nodes = []
    elements = []

    with open(filepath, 'r') as f:
        line = f.readline()

        # 跳到 NELEM
        while line and not line.startswith('NELEM='):
            line = f.readline()
        n_elem = int(line.strip().split('=')[1])

        for _ in range(n_elem):
            parts = f.readline().split()
            etype = int(parts[0])
            if etype == 9:  # quad
                elements.append([int(parts[1]), int(parts[2]),
                                 int(parts[3]), int(parts[4])])
            elif etype == 5:  # tri
                elements.append([int(parts[1]), int(parts[2]),
                                 int(parts[3])])

        # 跳到 NPOIN
        line = f.readline()
        while line and not line.startswith('NPOIN='):
            line = f.readline()
        n_nodes = int(line.strip().split('=')[1])

        for _ in range(n_nodes):
            parts = f.readline().split()
            nodes.append([float(parts[0]), float(parts[1])])

    return np.array(nodes), elements


def collect_edges(nodes, elements, xlim, ylim, margin=0.5):
    """收集视窗内的单元边, 返回 LineCollection 所需的 segments

    只收集至少一个顶点在扩展视窗内的单元, 避免全局绘制
    """
    xmin, xmax = xlim[0] - margin, xlim[1] + margin
    ymin, ymax = ylim[0] - margin, ylim[1] + margin

    segments = []
    for elem in elements:
        # 检查是否有顶点在视窗内
        in_view = False
        for ni in elem:
            x, y = nodes[ni]
            if xmin <= x <= xmax and ymin <= y <= ymax:
                in_view = True
                break
        if not in_view:
            continue

        # 添加单元的所有边
        n = len(elem)
        for i in range(n):
            n1, n2 = elem[i], elem[(i + 1) % n]
            segments.append([nodes[n1], nodes[n2]])

    return segments


def plot_zoomed_mesh(ax, nodes, elements, xlim, ylim, title, color='#002FA7'):
    """在指定区域画网格"""
    segments = collect_edges(nodes, elements, xlim, ylim)
    lc = LineCollection(segments, colors=color, linewidths=0.35, alpha=0.75)
    ax.add_collection(lc)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.set_facecolor('#F0F0F0')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('$x/c$', fontsize=10)
    ax.set_ylabel('$y/c$', fontsize=10)
    ax.tick_params(labelsize=9)


# ============================================================
# Main
# ============================================================
mesh_dir = Path(__file__).parent
out_dir = mesh_dir

meshes = [
    ('RAE2822_coarse.su2', 'Coarse'),
    ('RAE2822_medium.su2', 'Medium'),
    ('RAE2822_fine.su2',   'Fine'),
]

# --- 图1: 前缘放大 ---
xlim_le = (-0.05, 0.15)
ylim_le = (-0.08, 0.08)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, (fname, title) in zip(axes, meshes):
    fpath = mesh_dir / fname
    print(f"Reading {fname} ...")
    nodes, elements = read_su2_mesh(fpath)
    plot_zoomed_mesh(ax, nodes, elements, xlim_le, ylim_le, title)

plt.tight_layout()
out_le = out_dir / 'mesh_comparison_leading_edge.png'
fig.savefig(out_le, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out_le}")

# --- 图2: 尾缘放大 ---
xlim_te = (0.85, 1.10)
ylim_te = (-0.08, 0.08)

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, (fname, title) in zip(axes2, meshes):
    fpath = mesh_dir / fname
    nodes, elements = read_su2_mesh(fpath)
    plot_zoomed_mesh(ax, nodes, elements, xlim_te, ylim_te, title)

plt.tight_layout()
out_te = out_dir / 'mesh_comparison_trailing_edge.png'
fig2.savefig(out_te, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out_te}")

# --- 图3: 全局视图 ---
xlim_full = (-1.0, 2.5)
ylim_full = (-1.5, 1.5)

fig3, axes3 = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, (fname, title) in zip(axes3, meshes):
    fpath = mesh_dir / fname
    nodes, elements = read_su2_mesh(fpath)
    plot_zoomed_mesh(ax, nodes, elements, xlim_full, ylim_full, title)

plt.tight_layout()
out_full = out_dir / 'mesh_comparison_full.png'
fig3.savefig(out_full, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out_full}")
