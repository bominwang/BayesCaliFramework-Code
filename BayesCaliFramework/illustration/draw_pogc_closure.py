"""
Illustration of POGC (Probabilistic Orthogonal Gaussian Closure)
用颜色渐变表示软投影强度
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# 设置
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size'] = 14

OUT_BASE = (
    r"G:\code\GeneralizedBayes\BayesCaliFramework\illustration"
    r"\pogc_closure"
)


def emulator_surface(x, theta):
    """模拟器输出曲面 η(x, θ)"""
    return 1.2 * np.exp(-0.8 * ((x + 0.4)**2 + (theta - 0.5)**2))


def compute_gradient(f, x0, theta0, eps=1e-5):
    """计算梯度 (∂η/∂x, ∂η/∂θ)"""
    grad_x = (f(x0 + eps, theta0) - f(x0 - eps, theta0)) / (2 * eps)
    grad_theta = (f(x0, theta0 + eps) - f(x0, theta0 - eps)) / (2 * eps)
    return grad_x, grad_theta


def create_graded_plane(x0, theta0, z0, grad_x, grad_theta,
                       plane_size_x, plane_size_theta, resolution=15):
    """
    创建带投影强度渐变的切平面，并生成柱状体数据
    中心：高投影强度（深色，高柱）
    边缘：低投影强度（浅色，低柱）
    """
    # 生成网格点
    u = np.linspace(-plane_size_x, plane_size_x, resolution)
    v = np.linspace(-plane_size_theta, plane_size_theta, resolution)
    U, V = np.meshgrid(u, v)

    # 计算切平面上的点
    X_plane = x0 + U
    Theta_plane = theta0 + V
    Z_plane = z0 + grad_x * U + grad_theta * V

    # 计算投影强度：距离中心越远，强度越低
    # 使用高斯型衰减
    distance = np.sqrt(U**2 + V**2)
    max_distance = np.sqrt(plane_size_x**2 + plane_size_theta**2)

    # 投影强度：中心接近1，边缘接近0
    projection_strength = np.exp(-(distance / (max_distance * 0.5))**2)

    return X_plane, Theta_plane, Z_plane, projection_strength, U, V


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

    # 计算梯度（期望梯度）
    grad_x, grad_theta = compute_gradient(emulator_surface, x0, theta0)

    # 绘制曲面
    ax.plot_wireframe(X, Theta, Z,
                     color='#505050',
                     alpha=0.4,
                     linewidth=0.5,
                     rstride=4,
                     cstride=4,
                     zorder=1)

    plane_size_theta = 0.55
    plane_size_x = 0.45

    # 创建带渐变的切平面数据
    X_plane, Theta_plane, Z_plane, strength, U, V = create_graded_plane(
        x0, theta0, z0, grad_x, grad_theta,
        plane_size_x, plane_size_theta, resolution=15
    )

    # 创建自定义颜色映射：深蓝（中心，强度高）→ 浅蓝（边缘，强度低）
    # 中心颜色更深
    colors_list = ['#E3F2FD', '#64B5F6', '#1E90FF', '#0D47A1', '#001F3F']
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('projection_strength', colors_list, N=n_bins)

    # 1. 先绘制切平面底面（半透明）
    base_plane = ax.plot_surface(X_plane, Theta_plane, Z_plane,
                                 facecolors=cmap(strength),
                                 alpha=0.35,
                                 linewidth=0.2,
                                 edgecolor='#1E90FF',
                                 antialiased=True,
                                 shade=False,
                                 zorder=50)

    # 2. 绘制柱状体：从切平面网格的每个小格子沿法向量方向延伸
    bar_height_scale = 0.35  # 柱体高度缩放因子

    # 计算切平面的单位法向量（向上）
    n_x = -grad_x
    n_theta = -grad_theta
    n_z = 1.0
    norm_val = np.sqrt(n_x**2 + n_theta**2 + n_z**2)
    n_x_norm = n_x / norm_val
    n_theta_norm = n_theta / norm_val
    n_z_norm = n_z / norm_val

    # 遍历网格的每个小格子
    for i in range(X_plane.shape[0] - 1):
        for j in range(X_plane.shape[1] - 1):
            # 只绘制一部分，避免太密集
            if i % 2 == 0 and j % 2 == 0:
                # 获取网格小格子的四个角点（底面）
                bottom_vertices = [
                    [X_plane[i, j], Theta_plane[i, j], Z_plane[i, j]],
                    [X_plane[i, j+1], Theta_plane[i, j+1], Z_plane[i, j+1]],
                    [X_plane[i+1, j+1], Theta_plane[i+1, j+1], Z_plane[i+1, j+1]],
                    [X_plane[i+1, j], Theta_plane[i+1, j], Z_plane[i+1, j]]
                ]

                # 计算这个格子中心的投影强度（取四个角点的平均）
                avg_strength = (strength[i, j] + strength[i, j+1] +
                               strength[i+1, j+1] + strength[i+1, j]) / 4.0

                if avg_strength > 0.05:  # 只绘制明显的柱体
                    bar_height = avg_strength * bar_height_scale

                    # 顶面：底面每个顶点沿法向量方向延伸
                    top_vertices = []
                    for vertex in bottom_vertices:
                        x_t = vertex[0] + n_x_norm * bar_height
                        theta_t = vertex[1] + n_theta_norm * bar_height
                        z_t = vertex[2] + n_z_norm * bar_height
                        top_vertices.append([x_t, theta_t, z_t])

                    # 绘制柱体的四个侧面
                    for k in range(4):
                        next_k = (k + 1) % 4
                        vertices = [
                            bottom_vertices[k],
                            bottom_vertices[next_k],
                            top_vertices[next_k],
                            top_vertices[k]
                        ]
                        bar_face = Poly3DCollection([vertices],
                                                   alpha=0.45,
                                                   facecolor=cmap(avg_strength),
                                                   edgecolor='#003366',  # 深蓝色边框
                                                   linewidth=0.6,
                                                   zorder=60)
                        ax.add_collection3d(bar_face)

                    # 绘制柱体顶面
                    top_face = Poly3DCollection([top_vertices],
                                               alpha=0.55,
                                               facecolor=cmap(avg_strength),
                                               edgecolor='#003366',  # 深蓝色边框
                                               linewidth=0.6,
                                               zorder=61)
                    ax.add_collection3d(top_face)

    # 计算正交方向
    n_x = -grad_x
    n_theta = -grad_theta
    n_z = 1.0
    norm = np.sqrt(n_x**2 + n_theta**2 + n_z**2)
    n_x_normalized = n_x / norm
    n_theta_normalized = n_theta / norm
    n_z_normalized = n_z / norm

    arrow_length = 1.1
    arrow_dx = n_x_normalized * arrow_length
    arrow_dtheta = n_theta_normalized * arrow_length
    arrow_dz = n_z_normalized * arrow_length

    # 绘制主正交箭头（半透明）
    ax.quiver(x0, theta0, z0,
             arrow_dx, arrow_dtheta, arrow_dz,
             color='#0D47A1',
             arrow_length_ratio=0.25,
             linewidth=4.5,
             alpha=0.6,  # 半透明
             zorder=100)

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
    print(f"POGC闭包图形已保存")

    plt.show()


if __name__ == "__main__":
    main()
