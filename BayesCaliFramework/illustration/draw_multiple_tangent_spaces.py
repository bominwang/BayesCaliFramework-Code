"""
Illustration of Multiple Tangent Spaces with Random Orthogonal Directions
展示随机正交方向导致的多个切空间：
- 同一点θ上有多个切平面（不同的随机正交方向）
- 体现正交补空间的随机性
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib as mpl

# 设置
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size'] = 14

OUT_BASE = (
    r"G:\code\GeneralizedBayes\BayesCaliFramework\illustration"
    r"\multiple_tangent_spaces"
)


def emulator_surface(x, theta):
    """模拟器输出曲面 η(x, θ)"""
    return 1.2 * np.exp(-0.8 * ((x + 0.4)**2 + (theta - 0.5)**2))


def compute_gradient(f, x0, theta0, eps=1e-5):
    """计算梯度 (∂η/∂x, ∂η/∂θ)"""
    grad_x = (f(x0 + eps, theta0) - f(x0 - eps, theta0)) / (2 * eps)
    grad_theta = (f(x0, theta0 + eps) - f(x0, theta0 - eps)) / (2 * eps)
    return grad_x, grad_theta


def create_tangent_plane(x0, theta0, z0, grad_x, grad_theta,
                         plane_size_x, plane_size_theta):
    """
    创建一个切平面，基于给定的梯度
    """
    plane_vertices = []

    for dx in [-plane_size_x, plane_size_x]:
        for dtheta in [-plane_size_theta, plane_size_theta]:
            xi = x0 + dx
            thetai = theta0 + dtheta
            # 切平面方程：z = z0 + grad_x*(x-x0) + grad_theta*(theta-theta0)
            zi = z0 + grad_x * dx + grad_theta * dtheta
            plane_vertices.append([xi, thetai, zi])

    plane_vertices = np.array([
        plane_vertices[0],
        plane_vertices[2],
        plane_vertices[3],
        plane_vertices[1],
    ])

    return plane_vertices


def main():
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 创建网格
    x = np.linspace(-2, 1.5, 120)
    theta = np.linspace(-1.5, 2, 120)
    X, Theta = np.meshgrid(x, theta)
    Z = emulator_surface(X, Theta)

    # 选择曲面上的一个点
    x0, theta0 = -0.2, 0.5
    z0 = emulator_surface(x0, theta0)

    # 计算梯度
    grad_x, grad_theta = compute_gradient(emulator_surface, x0, theta0)

    # 绘制曲面 - 网格线
    ax.plot_wireframe(X, Theta, Z,
                     color='#505050',
                     alpha=0.4,
                     linewidth=0.5,
                     rstride=4,
                     cstride=4,
                     zorder=1)

    # 绘制3个切平面（模拟梯度的后验不确定性）
    plane_size_theta = 0.55
    plane_size_x = 0.45

    # 蓝色系：深浅不同
    edge_colors = ['#1E90FF', '#1565C0', '#0D47A1']
    face_colors = ['#B8E2F2', '#B8E2F2', '#B8E2F2']
    alphas = [0.4, 0.4, 0.4]  # 统一透明度
    linestyles = ['dashed', 'dashed', 'dashed']  # 全部虚线

    # 模拟梯度的后验采样：3个样本，更大的扰动让箭头方向差异更明显
    np.random.seed(123)  # 换个种子，让分布更好
    n_samples = 3
    gradient_samples = []
    # 手动设置梯度扰动，确保箭头方向有明显差异
    perturbations = [
        (0.0, 0.0),      # 第一个：真实梯度
        (0.5, -0.3),     # 第二个：向右下偏
        (-0.4, 0.4),     # 第三个：向左上偏
    ]
    for dx_pert, dtheta_pert in perturbations:
        grad_x_sample = grad_x + dx_pert
        grad_theta_sample = grad_theta + dtheta_pert
        gradient_samples.append((grad_x_sample, grad_theta_sample))

    for i, ((gx, gtheta), edge_color, face_color, alpha, linestyle) in enumerate(zip(
            gradient_samples, edge_colors, face_colors, alphas, linestyles)):
        plane_vertices = create_tangent_plane(x0, theta0, z0, gx, gtheta,
                                             plane_size_x, plane_size_theta)

        tangent_plane = Poly3DCollection([plane_vertices],
                                        alpha=alpha,
                                        facecolor=face_color,
                                        edgecolor=edge_color,
                                        linewidth=2.5,
                                        linestyle=linestyle,
                                        zorder=50 + i)
        ax.add_collection3d(tangent_plane)

        # 绘制对应的正交箭头
        n_x = -gx
        n_theta = -gtheta
        n_z = 1.0
        norm = np.sqrt(n_x**2 + n_theta**2 + n_z**2)
        n_x_normalized = n_x / norm
        n_theta_normalized = n_theta / norm
        n_z_normalized = n_z / norm

        arrow_length = 1.1  # 增加箭头长度，更明显
        arrow_dx = n_x_normalized * arrow_length
        arrow_dtheta = n_theta_normalized * arrow_length
        arrow_dz = n_z_normalized * arrow_length

        ax.quiver(x0, theta0, z0,
                 arrow_dx, arrow_dtheta, arrow_dz,
                 color=edge_color,
                 arrow_length_ratio=0.25,
                 linewidth=2.8,
                 alpha=0.85,
                 zorder=100 + i)

    # 绘制黑色球体
    ax.scatter([x0], [theta0], [z0],
              color='black', s=350, zorder=200, depthshade=False)

    # 设置坐标轴范围
    ax.set_xlim([-2, 1.5])
    ax.set_ylim([-1.5, 2])
    ax.set_zlim([0, Z.max() + 0.8])

    # 隐藏坐标轴
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.xaxis.line.set_visible(False)
    ax.yaxis.line.set_visible(False)
    ax.zaxis.line.set_visible(False)
    ax.set_axis_off()

    # 设置纯白背景
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    ax.xaxis.pane.set_facecolor('white')
    ax.yaxis.pane.set_facecolor('white')
    ax.zaxis.pane.set_facecolor('white')
    ax.xaxis.pane.set_alpha(1.0)
    ax.yaxis.pane.set_alpha(1.0)
    ax.zaxis.pane.set_alpha(1.0)

    # 设置视角
    ax.view_init(elev=20, azim=40)

    plt.tight_layout()

    # 保存
    fig.savefig(OUT_BASE + ".png", dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT_BASE + ".pdf", bbox_inches='tight', facecolor='white')
    print(f"图形已保存")

    plt.show()


if __name__ == "__main__":
    main()
