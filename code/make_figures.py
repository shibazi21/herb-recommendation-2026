"""生成最终报告插图（Pillow + NumPy）。"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figs"
FIG.mkdir(exist_ok=True)
REG = r"C:\Windows\Fonts\msyh.ttc"
BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
NAVY, TEAL, BLUE, ORANGE, GOLD, MUTED = (
    "#17324D", "#168C8C", "#4D7EA8", "#E4833A", "#D6A940", "#5F6F7D"
)
GRID, PALE = "#D8E0E7", "#F4F7FA"


def f(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)


def rr(d, box, fill, outline=None, width=3, radius=24):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def center(d, box, text, fnt, fill=NAVY, spacing=7):
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    dims = []
    for line in lines:
        b = d.textbbox((0, 0), line, font=fnt)
        dims.append((b[2] - b[0], b[3] - b[1]))
    h = sum(v for _, v in dims) + spacing * (len(lines) - 1)
    y = (y0 + y1 - h) / 2
    for line, (w, lh) in zip(lines, dims):
        d.text(((x0 + x1 - w) / 2, y), line, font=fnt, fill=fill)
        y += lh + spacing


def arrow(d, pts, color, width=11, head=24):
    d.line(pts, fill=color, width=width, joint="curve")
    x0, y0 = pts[-2]; x1, y1 = pts[-1]
    a = math.atan2(y1 - y0, x1 - x0)
    l = (x1 - head * math.cos(a - .55), y1 - head * math.sin(a - .55))
    r = (x1 - head * math.cos(a + .55), y1 - head * math.sin(a + .55))
    d.polygon([(x1, y1), l, r], fill=color)


def make_arch():
    im = Image.new("RGB", (2400, 1380), "white"); d = ImageDraw.Draw(im)
    d.text((60, 35), "v13 最终方案：症状数路由、零样本 PMI 与 Qwen 语义头", font=f(46, True), fill=NAVY)
    rr(d, (60, 210, 390, 430), "#EAF2F7", NAVY)
    center(d, (60, 210, 390, 430), "查询症状集合 S\n\n390 症状 / 805 药材\n测试集单症状 65.6%", f(28, True))
    rr(d, (470, 230, 760, 410), "#FFF4E8", ORANGE)
    center(d, (470, 230, 760, 410), "症状数路由\n\n|S| = 1 → Base-E\n|S| > 1 → 多症状专家", f(25, True))

    rr(d, (850, 135, 1530, 370), "#EAF2F7", BLUE)
    center(d, (850, 135, 1530, 370),
           "单症状：Base-E（6 模型，lr=1e-3）\n\nsid 64 + BGE 512 + cond 805 + pop 805\n2 层 256 BN/ReLU/Dropout · BCE · 15 轮\n屏蔽 130 味训练集未出现药材", f(26, True), spacing=6)
    rr(d, (850, 450, 1530, 765), "#EAF7F3", TEAL)
    center(d, (850, 450, 1530, 765),
           "多症状：原始 logits 加权集成\n\n0.2 Full(lr=5e-4, 10 种子)\n0.4 Full(lr=1e-3, 6 种子)\n0.3 CMM(lr=5e-4, 6 种子)\n0.1 CMM(lr=1e-3, 6 种子)", f(25, True), spacing=5)

    rr(d, (60, 790, 760, 1160), "#F0F4F8", NAVY)
    center(d, (60, 790, 760, 1160),
           "训练集统计特征\n\ncond = Σs P(h|s) · pop = log 频率\nFull 增补：maxp、minp、vote10、count\nCMM 增补：maxp、minp、count\n所有特征仅在训练集拟合", f(25), spacing=6)
    rr(d, (850, 850, 1180, 1160), "#FFF4E8", GOLD)
    center(d, (850, 850, 1180, 1160),
           "零样本条件 PMI\n\nQwen2.5-0.5B\nlog P(h|S)−log P(h|∅)\n查询内平均 · 2%", f(24, True), spacing=5)
    rr(d, (1210, 850, 1540, 1160), "#EAF7F3", TEAL)
    center(d, (1210, 850, 1540, 1160),
           "Qwen 最后 token 头\n\n末 token + 390 多热\n6 个 512 GELU 分类头\n30 轮 · 50% 融合", f(24, True), spacing=5)
    rr(d, (1670, 390, 2070, 790), "#FFF4E8", ORANGE)
    center(d, (1670, 390, 2070, 790),
           "最终打分\n\nv7 = 0.98·z(route)+0.02·z(PMI)\nFinal = 0.5·z(v7)\n+ 0.5·z(Qwen heads)\n\n全部药材先做行内标准化", f(25, True), spacing=8)
    rr(d, (2140, 475, 2340, 715), "#EAF7F3", TEAL)
    center(d, (2140, 475, 2340, 715), "Top-5\n\n逐药取\n最高 5 味\n同分按 ID", f(27, True))
    arrow(d, [(390, 320), (470, 320)], BLUE)
    arrow(d, [(760, 275), (805, 275), (805, 245), (850, 245)], BLUE)
    arrow(d, [(760, 365), (805, 365), (805, 600), (850, 600)], TEAL)
    arrow(d, [(760, 900), (805, 900), (805, 690), (850, 690)], NAVY)
    arrow(d, [(1530, 245), (1600, 245), (1600, 500), (1670, 500)], BLUE)
    arrow(d, [(1530, 600), (1600, 600), (1600, 600), (1670, 600)], TEAL)
    arrow(d, [(1015, 850), (1015, 815), (1600, 815), (1600, 745), (1670, 745)], GOLD)
    arrow(d, [(1540, 950), (1600, 950), (1600, 715), (1670, 715)], TEAL)
    arrow(d, [(2070, 590), (2105, 590), (2140, 590)], ORANGE)
    d.text((60, 1290), "验证协议：80/20 与 75/25 连续 user_id 切块；最终提交来自全量 27,012 条训练记录。",
           font=f(26), fill=MUTED)
    im.save(FIG / "fig1_arch.png", quality=95)


def make_results(m):
    b80, b75 = m["protocols"]["block80"], m["protocols"]["block75"]
    q = b80["final_qwen_last50_single_seed_proxy"]
    methods = [
        ("Base-E 单症状", b80["base_e"], "#7C96AD"),
        ("v7 路由（无 PMI）", b80["v7_route_no_pmi"], TEAL),
        ("v7 + 2% PMI", b80["v7_pmi02"], ORANGE),
        ("最终 Qwen 语义融合", q, "#D6A940"),
    ]
    cols = [("all", "整体"), ("1", "1 症状"), ("2", "2 症状"), ("3_plus", "≥3 症状")]
    im = Image.new("RGB", (2300, 1120), "white"); d = ImageDraw.Draw(im)
    d.text((65, 38), "Qwen 最后 token 语义融合进一步刷新切块结果", font=f(44, True), fill=NAVY)
    d.text((65, 105), "5,402 条验证处方；最终行来自 6 个 Qwen 最后 token 语义头 + v7 的 50/50 融合",
           font=f(26), fill=MUTED)
    x0, x1, y0, y1 = 150, 2140, 210, 900
    ymin, ymax = .17, .275
    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5
        yy = y1 - (val - ymin) / (ymax - ymin) * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=GRID, width=2)
        d.text((62, yy - 16), f"{val:.3f}", font=f(24), fill=MUTED)
    gw = (x1 - x0) / 4; bw = 92; gap = 18
    colors = [m[2] for m in methods]
    for gi, (key, title) in enumerate(cols):
        gx = x0 + gi * gw + 105
        for mi, (_, met, _) in enumerate(methods):
            v = met[key]; xa = gx + mi * (bw + gap)
            ya = y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)
            rr(d, (xa, ya, xa + bw, y1), colors[mi], radius=10)
            d.text((xa - 4, ya - 35), f"{v:.4f}", font=f(19, mi == 3), fill=NAVY)
        tw = d.textbbox((0, 0), title, font=f(29, True))
        d.text((gx + 190 - (tw[2] - tw[0]) / 2, y1 + 24), title, font=f(28, True), fill=NAVY)
    # 75/25 summary card
    rr(d, (1510, 82, 2160, 190), "#FFF4E8", ORANGE)
    d.text((1540, 94), "75/25 切块整体 F1@5（n=6,753）", font=f(24, True), fill=NAVY)
    d.text((1540, 138),
           f"Base-E {b75['base_e']['all']:.4f}  →  无 PMI {b75['v7_route_no_pmi']['all']:.4f}  →  "
           f"2% PMI {b75['v7_pmi02']['all']:.4f}", font=f(23), fill=TEAL)
    lx, ly = 240, 1005
    for i, (lab, _, col) in enumerate(methods):
        xx = 160 + i * 505
        rr(d, (xx, ly, xx + 36, ly + 25), col, radius=5)
        d.text((xx + 48, ly - 5), lab, font=f(26), fill=NAVY)
    im.save(FIG / "fig2_results.png", quality=95)


def make_platform(p):
    wanted = ["v3", "v5", "v6", "v7+pmi02", "v8_bce", "v9_pmi15_05", "v12_qwen30", "v13_qwenlast50", "v14_12head"]
    by_name = {r["version"]: r for r in p["history"]}
    rows = [by_name[k] for k in wanted]
    im = Image.new("RGB", (2300, 1180), "white"); d = ImageDraw.Draw(im)
    d.text((65, 40), "平台迭代轨迹：最终最佳为 0.192208（第 61 名，+10.29%）",
           font=f(43, True), fill=NAVY)
    d.text((65, 106), "最终最佳来自 50% v7 路由+PMI 与 50% Qwen 最后 token 语义头的融合",
           font=f(26), fill=MUTED)
    x0, x1, y0, y1 = 220, 2140, 210, 950
    ymin, ymax = .1878, .1926
    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5
        yy = y1 - (val - ymin) / (ymax - ymin) * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=GRID, width=2)
        d.text((88, yy - 17), f"{val:.4f}", font=f(24), fill=MUTED)
    pts = []
    for i, row in enumerate(rows):
        xx = x0 + i * (x1 - x0) / (len(rows) - 1)
        yy = y1 - (row["score"] - ymin) / (ymax - ymin) * (y1 - y0)
        pts.append((xx, yy))
    d.line(pts, fill=BLUE, width=7)
    for i, ((xx, yy), row) in enumerate(zip(pts, rows)):
        best = row["score"] == p["best_score"]
        col = ORANGE if best else BLUE
        r = 17 if best else 12
        d.ellipse((xx - r, yy - r, xx + r, yy + r), fill=col, outline="white", width=3)
        label = f"{row['score']:.4f}"
        tw = d.textbbox((0, 0), label, font=f(21, best))[2]
        d.text((xx - tw / 2, yy - 48), label, font=f(21, best), fill=ORANGE if best else NAVY)
        short = ["v3", "v5", "v6", "v7+PMI", "v8 BCE", "v9 1.5B", "v12 Qwen", "v13 最佳", "v14 12头"][i]
        # rotate labels by alternating vertical offsets to avoid overlap
        tw2 = d.textbbox((0, 0), short, font=f(20))[2]
        d.text((xx - tw2 / 2, y1 + (52 if i % 2 else 22)), short, font=f(20), fill=MUTED)
    # Key card
    rr(d, (1040, 1040, 2180, 1128), "#FFF4E8", ORANGE)
    d.text((1070, 1058),
           "最佳 v13：v7+PMI 50% + Qwen 最后 token 头 50%（0.192208）",
           font=f(25, True), fill=NAVY)
    im.save(FIG / "fig3_platform.png", quality=95)


def main():
    metrics = json.loads((ROOT / "result" / "holdout_metrics.json").read_text(encoding="utf-8"))
    platform = json.loads((ROOT / "result" / "platform_results.json").read_text(encoding="utf-8"))
    make_arch(); make_results(metrics); make_platform(platform)
    print("已生成最终报告插图：", FIG)


if __name__ == "__main__":
    main()
