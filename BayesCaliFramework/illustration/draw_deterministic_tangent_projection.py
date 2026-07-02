"""
Illustration of Deterministic Tangent Space and Orthogonal Projection
展示 Kennedy & O'Hagan 正交高斯过程的几何含义：
- 曲面 z = η(x, θ): 模拟器输出
- 蓝色切平面：沿 ∂η/∂θ 方向（校准参数可改变的方向）
- 蓝色箭头：垂直于切平面的正交方向（模型偏差应存在的空间）
- 黑色球体：点 θ，一半在切平面上方，一半在下方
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
    r"\deterministic_tangent_projection"
)


def emulator_surface(x, theta):
    """
    模拟器输出曲面 η(x, θ)
    单峰高斯型函数，峰值在中心偏左上
    """
    return 1.2 * np.exp(-0.8 * ((x + 0.4)**2 + (theta - 0.5)**2))


def compute_gradient(f, x0, theta0, eps=1e-5):
    """计算梯度 (∂η/∂x, ∂η/∂θ)"""
    grad_x = (f(x0 + eps, theta0) - f(x0 - eps, theta0)) / (2 * eps)
    grad_theta = (f(x0, theta0 + eps) - f(x0, theta0 - eps)) / (2 * eps)
    return grad_x, grad_theta


def main():
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 创建网格
    x = np.linspace(-2, 1.5, 120)
    theta = np.linspace(-1.5, 2, 120)
    X, Theta = np.meshgrid(x, theta)
    Z = emulator_surface(X, Theta)

    # 选择曲面上的一个点 - 在峰值附近
    x0, theta0 = -0.2, 0.5
    z0 = emulator_surface(x0, theta0)

    # 计算梯度
    grad_x, grad_theta = compute_gradient(emulator_surface, x0, theta0)

    # 首先绘制曲面 - 改成网格线（wireframe），颜色加深
    ax.plot_wireframe(X, Theta, Z,
                     color='#505050',
                     alpha=0.4,
                     linewidth=0.5,
                     rstride=4,
                     cstride=4,
                     zorder=1)

    # 构造切平面 - 穿过点的中心
    plane_size_theta = 0.55
    plane_size_x = 0.45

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

    # 绘制切平面 - 颜色更淡，保留边框
    tangent_plane = Poly3DCollection([plane_vertices],
                                    alpha=0.45,
                                    facecolor='#B8E2F2',
                                    edgecolor='#1E90FF',
                                    linewidth=2.5,
                                    zorder=50)
    ax.add_collection3d(tangent_plane)

    # 绘制黑色球体 - 最高zorder，完全不透明
    ax.scatter([x0], [theta0], [z0],
              color='black', s=350, zorder=200, depthshade=False)

    # 计算正交方向（切平面的法向量）
    # 法向量 n = (-grad_x, -grad_theta, 1) 指向外侧
    n_x = -grad_x
    n_theta = -grad_theta
    n_z = 1.0
    norm = np.sqrt(n_x**2 + n_theta**2 + n_z**2)
    n_x_normalized = n_x / norm
    n_theta_normalized = n_theta / norm
    n_z_normalized = n_z / norm

    arrow_length = 1.2
    arrow_dx = n_x_normalized * arrow_length
    arrow_dtheta = n_theta_normalized * arrow_length
    arrow_dz = n_z_normalized * arrow_length

    # 绘制正交箭头
    ax.quiver(x0, theta0, z0,
             arrow_dx, arrow_dtheta, arrow_dz,
             color='#1E90FF',
             arrow_length_ratio=0.25,
             linewidth=3.8,
             zorder=100)

    # 设置坐标轴范围
    ax.set_xlim([-2, 1.5])
    ax.set_ylim([-1.5, 2])
    ax.set_zlim([0, Z.max() + 0.8])

    # 隐藏坐标轴，去掉黑色边框
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)

    # 完全隐藏坐标轴的线条和边框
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
    ax.xaxis.pane.set_edgecolor('white')
    ax.yaxis.pane.set_edgecolor('white')
    ax.zaxis.pane.set_edgecolor('white')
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
