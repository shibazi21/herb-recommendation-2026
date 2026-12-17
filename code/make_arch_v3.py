"""重绘 v3 方案结构图（两分支 + 两项闭式统计融合）。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
FIG = Path(r'D:\zy\WEB\herb_fusion\figs')

fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=300)
ax.set_xlim(0, 9.9)
ax.set_ylim(0, 4.2)
ax.axis('off')


def box(x, y, w, h, text, fc='#eef3fb', ec='#4c72b0', style='-', fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04',
                                linewidth=0.9, facecolor=fc, edgecolor=ec, linestyle=style))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, linespacing=1.45)


def arrow(x1, y1, x2, y2, style='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7,
                                 lw=0.9, color='#444444', linestyle=style))


YC, HE = 2.45, 0.78   # 分支 C 行
YE = 0.52             # 分支 E 行
YM = 1.48             # 统计项行

box(0.02, 1.02, 1.10, 0.78, '症状集合 $S$\n平均 1.5 个', '#f7f7f7', '#888888')
box(1.30, 1.02, 1.10, 0.78, '多热编码\n$x\\in\\{0,1\\}^{390}$')

box(2.58, YC, 1.62, HE, '分支 C\n隐层 512 · Dropout 0.2')
box(4.36, YC, 1.30, HE, '输出 805 维\n3 种子 z 平均')
box(2.58, YE - 0.02, 1.62, HE, '分支 E\n拼接 805 维先验特征')
box(4.36, YE - 0.02, 1.30, HE, '隐层 512\n3 种子 z 平均')

arrow(1.12, 1.41, 1.30, 1.41)
arrow(2.40, 1.55, 2.58, 2.60)
arrow(2.40, 1.25, 2.58, 0.90)
arrow(4.20, YC + HE / 2, 4.36, YC + HE / 2)
arrow(4.20, YE + HE / 2 - 0.02, 4.36, YE + HE / 2 - 0.02)

box(2.58, YM - 0.05, 1.62, 0.66, '统计先验 $P(h|s)$\nIDF 加权', '#fdf3e7', '#dd8452', '--', 7.0)
box(4.36, YM - 0.05, 1.30, 0.66, '朴素贝叶斯\nlog 证据叠加', '#fdf3e7', '#dd8452', '--', 7.0)
arrow(2.40, 1.41, 2.58, 1.65, '--')
arrow(4.20, 1.65, 4.36, 1.65, '--')

box(5.86, 1.00, 1.28, 1.92, '行内 z-score\n加权融合\n1 : 1 : 0.1 : 0.2', '#f0eef7', '#7b6db0', fs=7.4)
box(7.36, 1.16, 1.36, 1.60, '取前 5 味\n同分按 ID 升序', '#f0eef7', '#7b6db0')
box(8.88, 1.44, 0.92, 1.04, 'Top-5\n推荐', '#eaf5ea', '#55a868')

arrow(5.70, YC + HE / 2, 5.86, 2.35)
arrow(5.70, 1.65, 5.86, 1.80)
arrow(5.70, YE + HE / 2 - 0.02, 5.86, 1.30)
arrow(7.14, 1.96, 7.36, 1.96)
arrow(8.72, 1.96, 8.88, 1.96)

ax.text(4.95, 3.72, '本文方案：两分支多热网络 + 两项闭式统计项线性融合', ha='center', fontsize=9.2)
ax.text(2.58, 3.36, '神经分支（BCE · Adam · lr 3e-3 · 80 轮）', fontsize=7.0, color='#4c72b0')
ax.text(2.58, 0.06, '虚线为闭式统计对照项，融合权重由验证集 625 组网格搜索确定',
        fontsize=6.9, color='#dd8452')
fig.tight_layout()
fig.savefig(FIG / 'fig2_arch.png')
plt.close(fig)
print('已重绘 fig2_arch.png')