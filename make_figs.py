"""生成报告用图：数据概览、模型结构、结果对比。依赖 result/summary.json。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9

OUT = Path(r'D:\zy\WEB\herb_fusion')
FIG = OUT / 'figs'
FIG.mkdir(exist_ok=True)
S = json.loads((OUT / 'result' / 'summary.json').read_text(encoding='utf-8'))


def fig_data():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ax = axes[0]
    keys = S['data']['symptom_count_keys']
    x = np.arange(len(keys))
    w = 0.38
    ax.bar(x - w/2, S['data']['symptom_count_train'], w, label='训练集 (27,012)', color='#4c72b0')
    ax.bar(x + w/2, S['data']['symptom_count_test'], w, label='测试集 (6,753)', color='#dd8452')
    ax.set_yscale('log')
    ax.set_xticks(x, keys)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_xlabel('一条处方的症状个数')
    ax.set_ylabel('记录数（对数）')
    ax.set_title('(a) 症状个数分布', fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    freq = np.array(S['data']['herb_freq_sorted'])
    ax.plot(np.arange(1, len(freq) + 1), np.maximum(freq, 0.5), color='#55a868', lw=1.2)
    ax.set_yscale('log')
    ax.set_xlabel('中药按出现频次排序')
    ax.set_ylabel('出现记录数（对数）')
    ax.set_title('(b) 中药使用频次长尾', fontsize=9.5)
    ax.annotate(f'130 味从未出现\n281 味 < 5 次', xy=(700, 1), xytext=(430, 60),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / 'fig1_data.png', dpi=300)
    plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.3)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#eef3fb', ec='#4c72b0', style='-', fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05',
                                    linewidth=1.0, facecolor=fc, edgecolor=ec, linestyle=style))
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, linespacing=1.4)

    def arrow(x1, y1, x2, y2, style='-'):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
                                     lw=1.0, color='#444444', linestyle=style))

    y_main, h = 1.72, 0.72
    box(0.08, y_main, 1.28, h, '症状集合 $S_u$\n（平均 1.5 个）', '#f7f7f7', '#888888')
    box(1.72, y_main, 1.30, h, '多热编码\n$x\\in\\{0,1\\}^{390}$')
    box(3.40, y_main, 1.42, h, '隐层 512\nReLU + Dropout')
    box(5.20, y_main, 1.32, h, '输出层\n805 维打分')
    box(6.90, y_main, 1.32, h, '5 种子\nz-score 平均')
    box(8.60, y_main, 1.10, h, 'Top-5\n推荐', '#eaf5ea', '#55a868')

    for x1, x2 in ((1.36, 1.72), (3.02, 3.40), (4.82, 5.20), (6.52, 6.90), (8.22, 8.60)):
        arrow(x1, y_main + h/2, x2, y_main + h/2)

    y_b, hb = 0.55, 0.62
    box(1.72, y_b, 1.30, hb, '症状-药物\n条件概率 $P(h|s)$', '#fdf3e7', '#dd8452', '--', 7.2)
    box(3.40, y_b, 1.42, hb, 'IDF 加权\n累加取对数', '#fdf3e7', '#dd8452', '--', 7.2)
    box(5.20, y_b, 1.32, hb, '统计先验打分', '#fdf3e7', '#dd8452', '--', 7.2)
    arrow(2.37, y_main, 2.37, y_b + hb, '--')
    arrow(3.02, y_b + hb/2, 3.40, y_b + hb/2, '--')
    arrow(4.82, y_b + hb/2, 5.20, y_b + hb/2, '--')

    ax.text(5.0, 3.02, '本文模型：多热症状编码 + 单隐层非线性打分 + 多种子集成',
            ha='center', fontsize=9.2)
    ax.text(0.08, 0.12, '虚线为对照/消融分支：统计先验（与神经分支融合无增益）',
            fontsize=7.0, color='#dd8452')
    ax.text(5.86, 1.45, 'BCE 损失 · Adam · 40 轮', fontsize=6.9, color='#555555', ha='center')
    fig.tight_layout()
    fig.savefig(FIG / 'fig2_arch.png', dpi=300)
    plt.close(fig)


def fig_result():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    names = [m['short'] for m in S['methods'] if m['f1_at5'] is not None]
    vals = [m['f1_at5'] for m in S['methods'] if m['f1_at5'] is not None]
    colors = ['#bbbbbb', '#8c8c8c', '#dd8452', '#7aa6d8', '#4c72b0']
    bars = ax.bar(names, vals, color=colors[:len(names)], width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.004, f'{v:.4f}', ha='center', fontsize=7.5)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel('F1@5（本地留出集）')
    ax.set_title('(a) 不同方法的 F1@5', fontsize=9.5)
    ax.tick_params(axis='x', labelsize=7.5)
    ax.grid(axis='y', alpha=0.25, lw=0.5)

    ax = axes[1]
    groups = ['1 症状', '2 症状', '≥3 症状']
    series = [(m['short'], m['by_symptom_count']) for m in S['methods'] if m.get('by_symptom_count')]
    x = np.arange(len(groups)); w = 0.8 / len(series)
    palette = ['#bbbbbb', '#dd8452', '#8c8c8c', '#4c72b0']
    for i, (name, d) in enumerate(series):
        vals = [d[g] for g in groups]
        ax.bar(x + i*w - 0.4 + w/2, vals, w*0.92, label=name, color=palette[i % len(palette)])
    ax.set_xticks(x, groups)
    ax.set_ylabel('F1@5')
    ax.set_ylim(0, 0.345)
    ax.set_title('(b) 按症状个数分组', fontsize=9.5)
    ax.legend(frameon=True, framealpha=0.95, edgecolor='none', fontsize=6.8, loc='upper left')
    ax.grid(axis='y', alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / 'fig3_result.png', dpi=300)
    plt.close(fig)


def fig_ablation():
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    rows = S['ablation']
    names = [r['tag'] for r in rows]
    single = [float(np.mean(r['per_seed'])) for r in rows]
    ens = [r['ensemble'] for r in rows]
    x = np.arange(len(rows)); w = 0.36
    ax.bar(x - w/2, single, w, label='单模型（3 seed 平均）', color='#9ec3e6')
    ax.bar(x + w/2, ens, w, label='3 seed 集成', color='#4c72b0')
    ax.set_xticks(x, names, fontsize=7.5, rotation=12)
    ax.set_ylim(min(single) - 0.01, max(ens) + 0.012)
    ax.set_ylabel('F1@5')
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis='y', alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / 'fig4_ablation.png', dpi=300)
    plt.close(fig)


fig_data(); fig_arch(); fig_result(); fig_ablation()
print('图已生成:', list(p.name for p in FIG.glob('*.png')))