"""重绘报告用图（切块验证口径的真实数字）。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
FIG = Path(r'D:\zy\WEB\herb_fusion\figs')

# 图 2：各方法整体与分桶
methods = ['热门 Top-5', '症状先验', '朴素贝叶斯', '本文 v3']
data = np.array([[0.1749, 0.1688, 0.1880, 0.1893],
                 [0.2211, 0.2149, 0.2380, 0.2295],
                 [0.2255, 0.2154, 0.2459, 0.2524],
                 [0.2341, 0.2205, 0.2582, 0.2757]])
groups = ['整体', '1 个症状', '2 个症状', '≥3 个症状']
x = np.arange(len(groups))
w = 0.2
fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)
colors = ['#9aa5b1', '#8fb8de', '#5b8db8', '#c0504d']
for i, m in enumerate(methods):
    b = ax.bar(x + (i - 1.5) * w, data[i], w, label=m, color=colors[i])
    for r, v in zip(b, data[i]):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.003, f'{v:.3f}', ha='center', fontsize=6.5)
ax.set_xticks(x, groups)
ax.set_ylim(0, 0.33)
ax.set_ylabel('F1@5')
ax.legend(fontsize=8, ncol=4, loc='upper left', frameon=False)
ax.set_title('各方法在切块留出集（5,402 条）上的 F1@5', fontsize=10)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / 'fig3_v3.png')
plt.close(fig)

# 图 3：改进尝试的收益
tries = ['本文 v3（最终）', '双分支 C+E', '秩归一化融合', 'IDF 加权证据合并',
         '药材名语义平滑', '5 种子扩容 + 低容量分支', 'LightGBM 列表排序',
         'NMF 主题先验', 'PPMI + SVD 低秩']
vals = [0.2341, 0.2329, 0.2329, 0.2318, 0.2303, 0.2305, 0.2288, 0.2075, 0.0138]
fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=200)
y = np.arange(len(tries))[::-1]
cols = ['#c0504d'] + ['#9aa5b1'] * (len(tries) - 1)
ax.barh(y, vals, 0.6, color=cols)
for yi, v in zip(y, vals):
    ax.text(v + 0.002, yi, f'{v:.4f}', va='center', fontsize=7)
ax.axvline(0.2341, color='#c0504d', ls='--', lw=0.8)
ax.set_yticks(y, tries, fontsize=8)
ax.set_xlim(0, 0.27)
ax.set_xlabel('F1@5（切块验证集）', fontsize=9)
ax.set_title('各类改进尝试相对最终方案的收益（虚线为 v3）', fontsize=10)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / 'fig4_tries.png')
plt.close(fig)
print('图已重绘：fig3_v3.png, fig4_tries.png')