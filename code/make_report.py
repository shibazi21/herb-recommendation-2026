"""按课程模板生成最终 v7 课程设计报告 DOCX。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figs"
OUT = ROOT / "report" / "课程设计报告_中药处方推荐_最终版.docx"
METRICS = json.loads((ROOT / "result" / "holdout_metrics.json").read_text(encoding="utf-8"))


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    old = tc_pr.find(qn("w:shd"))
    if old is None:
        old = OxmlElement("w:shd"); tc_pr.append(old)
    old.set(qn("w:fill"), fill)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text in ("— ", None, " —"):
        if text is None:
            fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
            r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr"); sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), "18"); rpr.append(sz); r.append(rpr)
            t = OxmlElement("w:t"); t.text = "1"; r.append(t); fld.append(r); paragraph._p.append(fld)
        else:
            run = paragraph.add_run(text)
            run.font.name = "Times New Roman"; run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(100, 110, 120)


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
add_page_number(sec.footer.paragraphs[0])
style = doc.styles["Normal"]
style.font.name = "Times New Roman"; style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.line_spacing = 1.35
style.paragraph_format.space_before = Pt(0); style.paragraph_format.space_after = Pt(0)
doc.core_properties.title = "基于症状数路由、零样本 PMI 与 Qwen 语义头的中药处方推荐"
doc.core_properties.author = "李春阳"
doc.core_properties.subject = "WEB搜索与推荐系统导论课程设计报告"


def para(text="", size=10.5, bold=False, align="justify", indent=True, font="宋体",
         before=0, after=0, line=1.35, color=None):
    p = doc.add_paragraph()
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    pf = p.paragraph_format; pf.line_spacing = line; pf.space_before = Pt(before); pf.space_after = Pt(after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    r = p.add_run(text); r.font.name = "Times New Roman"; r.font.size = Pt(size); r.bold = bold
    r._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color:
        r.font.color.rgb = RGBColor(*color)
    return p


def heading(text):
    p = para(text, 12, True, "left", False, "黑体", 9, 3, 1.2, (23, 50, 77)); p.paragraph_format.keep_with_next = True; return p


def sub(text):
    p = para(text, 10.5, True, "left", False, "黑体", 5, 2, 1.2); p.paragraph_format.keep_with_next = True; return p


def caption(text):
    return para(text, 9, True, "center", False, "黑体", 2, 7, 1.0, (70, 80, 90))


def figure(name, width, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(0); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width)); caption(cap)


def table(header, rows, widths, fs, cap, best_row=None):
    t = doc.add_table(rows=1, cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.width = Cm(widths[i]); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER; shade(c, "17324D")
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0
        r = p.add_run(str(h)); r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(fs)
        r.font.color.rgb = RGBColor(255, 255, 255); r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            c = cells[i]; c.width = Cm(widths[i]); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade(c, "FFE7D4" if best_row == ri else ("EDF3F7" if ri % 2 == 0 else "FFFFFF"))
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(str(v)); r.font.name = "Times New Roman"; r.font.size = Pt(fs); r.bold = best_row == ri
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}"); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:color"), "C9D2DA"); borders.append(el)
    t._tbl.tblPr.append(borders)
    tr_pr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); tr_pr.append(th)
    for ri, row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if ri < len(t.rows) - 1:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    caption(cap)


def code_block(lines, cap):
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; c = t.rows[0].cells[0]; c.width = Cm(16); shade(c, "F3F6F8")
    for i, ln in enumerate(lines):
        p = c.paragraphs[0] if i == 0 else c.add_paragraph(); p.paragraph_format.line_spacing = 1.04; p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ln); r.font.name = "Consolas"; r.font.size = Pt(8.15); r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}"); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:color"), "D4DCE3"); borders.append(el)
    t._tbl.tblPr.append(borders); caption(cap)


# 封面
para("", indent=False)
para("课程设计报告", 26, True, "center", False, "黑体", 30, 0, 1.35, (23, 50, 77))
para("2026 年秋季学期", 14, False, "center", False, "黑体", 8, 34)
for k, v in [("课程名称", "WEB搜索与推荐系统导论"), ("课程代码", "C402005B"), ("学　　号", "26126128"),
             ("学生姓名", "李春阳"), ("指导教师", "邬俊"), ("提交日期", "2026 年 12 月 19 日")]:
    para(f"{k}　　{v}", 12, False, "center", False, after=7)
para("代码链接：https://github.com/shibazi21/herb-recommendation-2026", 11, False, "center", False, before=46)
doc.add_page_break()

# 正文
para("基于症状数路由、零样本 PMI 与 Qwen 语义头的推荐", 16, True, "center", False, "黑体", 0, 10, 1.35, (23, 50, 77))
heading("一、引言")
para("给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，以记录宏平均 F1@5 评价。课程数据含 33,765 条处方，"
     "其中训练 27,012 条、测试 6,753 条，覆盖 390 个症状和 175,943 次正交互；训练集单症状记录占 70.87%，"
     "平均每方 6.51 味药。由于输入只有症状，问题实质是估计条件概率 P(h|S)，难点是样本稀疏、药材长尾以及症状分布随数据顺序漂移。")
para("最终方案在 v7 路由基础上增加 Qwen 语义头：单症状查询使用 6 个 Base-E 网络，多症状查询使用 Full 与 CMM 两类特征、"
     "两种学习率的四路原始 logits 集成，并加入 2% Qwen 零样本 PMI；再把该分数与 6 个 Qwen 最后 token 语义头按 50/50 "
     "融合。路由使容量匹配查询结构，原始 logits 保留置信度，PMI 与隐状态语义则为低频和现代症状补充知识。")
para("该方法在 80/20 切块上，v7 为 0.232804、最终语义融合的单种子本地代理为 0.233715；75/25 上 v7 为 0.229521。"
     "课程平台最终最佳为 0.192208，较官方基线提升 10.29%，排名第 61；与旧版 v3 的 0.189906 相比净提升 0.002302。")

heading("二、相关工作")
para("中药推荐已有知识图谱路线。Yang 等将药性、归经等属性构造为异构图，以多层图卷积融合症状—药材表示[1]；"
     "其收益依赖结构化药性字段，本数据不含这些属性。协同过滤路线以 NCF[2]、BPR[3] 为代表，课程基线则把 ID 嵌入"
     "与药名 BGE 向量[4] 构造成双塔；药名相似度不能替代处方频率证据。大模型路线以 TreatRAG 为代表[5]，"
     "依赖可检索的医案文本，本任务每条样本只有短症状集合。")
para("本文不复制外部处方，而把课程统计、预训练药名向量与冻结语言模型的条件似然结合。与常规随机划分工作不同，"
     "所有设计同时用 80/20 与 75/25 连续 user_id 切块验证，再用平台反馈筛选；最终保留的方案不是离线单点最高，"
     "而是切块与线上都稳定的 v7。")

heading("三、所提出方案")
sub("3.1　问题形式化与解码")
para("记查询症状集合 S、真实药材集合 G、推荐集合 R（|R|=5），命中数 h=|R∩G|，单条记录 F1@5=2h/(5+|G|)。"
     "预测时 |G| 固定，若 p(h) 是药材 h 属于处方的条件概率，则 E[F1@5]=[2/(5+|G|)]Σ(h∈R)p(h)，对入选集合线性。"
     "因此逐药取概率最大的 5 味即为期望 F1@5 的精确最优解；同分按药材 ID 升序。集合级多样性或覆盖率重排与该指标冲突。")
sub("3.2　连续切块验证")
para("训练 user_id 为 0–27011，测试为 27012–33764，按编号首尾切分且测试集症状分布更偏现代临床。采用 80/20 切块"
     "（训练 0–21609、验证 21610–27011）及 75/25 切块（训练 0–20258、验证 20259–27011）。前者用于常规消融，"
     "后者更接近线上的分布偏移并用于最终联合调权。所有模型固定独立随机流，评价覆盖整体、单症状、双症状和 ≥3 症状。")
sub("3.3　统计特征与路由网络")
para("对每个症状 s 由训练集估计 P(h|s)，构造四组基础特征：64 维症状 ID 嵌入均值、512 维症状名 BGE 向量均值、"
     "805 维条件概率和 cond=ΣP(h|s) 与 805 维对数频率 pop，共 2186 维。Full 模型再拼接逐药最大值 maxp、最小值 minp、"
     "各症状 Top-10 得票均值 vote10 和 10 维症状数独热；CMM 仅拼接 maxp、minp 与症状数独热。maxp/minp 与 vote10 "
     "均逐行归一化。共享主干为 Linear→BN→ReLU→Dropout(0.1) 的两层 256 维 MLP，BCE 训练 15 轮，训练和预测时把"
     "130 味零频药材置为 −∞。")
para("单症状路由使用 Base-E 的 6 个 lr=10⁻³ 成员。多症状路由先分别对成员原始 logits 取均值，再按下式相加："
     "0.2·Full(lr=5×10⁻⁴,10 种子)+0.4·Full(lr=10⁻³,6 种子)+0.3·CMM(lr=5×10⁻⁴,6 种子)+0.1·CMM(lr=10⁻³,6 种子)。"
     "两个学习率与两类特征提供误差多样性；权重在 75/25、80/20 的多症状切块上联合选取，避免只迎合单一验证集。")
sub("3.4　零样本条件 PMI 与最终融合")
para("使用未微调的 Qwen2.5-0.5B，对每个症状 s 与药名 h 计算条件对数似然差 PMI(s,h)=log P(h|s)−log P(h|空症状)。"
     "查询分数取所含症状 PMI 的均值，并只在训练集出现过的药材上做行内 z-score，得到 Score_v7=0.98·z(route)+0.02·z(PMI)。"
     "PMI 单独仅有 0.0262，不能独立推荐；它以小权重修正神经模型的语义偏差。")
para("同一冻结 Qwen2.5-0.5B 的最后一个非 padding token 隐状态再拼接 390 维症状多热，训练 6 个两层 512 维 GELU "
     "分类头（Dropout 0.3、30 轮）。最终分数为 Final=0.5·Score_v7+0.5·z(Qwen_last_heads)，把处方统计路由与上下文"
     "语义表示等权融合。结构见图 1，流程见算法 1。")
figure("fig1_arch.png", 15.8, "图 1　最终 v13：v7 路由、2% 零样本 PMI 与 Qwen 最后 token 语义头")
code_block([
    "Algorithm 1  Final v13 inference(S_query)",
    " 1  if |S| == 1:  score_base <- mean_raw_logits(Base-E, seeds 30001..30006)",
    " 2  else: score_multi <- 0.2*Full5 + 0.4*Full1 + 0.3*CMM5 + 0.1*CMM1",
    " 3  mask all 130 herbs never seen in training as -infinity",
    " 4  z_route <- rowwise_zscore(score_base on |S|=1 else score_multi)",
    " 5  z_pmi   <- rowwise_zscore(mean_{s in S} [log P_Qwen(h|s)-log P_Qwen(h|empty)])",
    " 6  score_v7 <- 0.98*z_route + 0.02*z_pmi",
    " 7  qwen <- z(mean seed raw_logits(Qwen_Head([last_hidden, multi_hot])))",
    " 8  score <- 0.5*score_v7 + 0.5*qwen",
    " 9  return Top-5(score), ties by ascending item_id",
], "算法 1　最终方案的推理流程")

heading("四、实验结果")
sub("4.1　实验设计")
para("80/20 验证集含 5,402 条处方（单症状 3,733、双症状 1,083、≥3 症状 586）；75/25 验证集含 6,753 条"
     "（4,669、1,342、742）。最终测试集 6,753 条中单症状 4,428 条、多症状 2,325 条，故单/多路由比例与训练分布匹配。"
     "所有成员训练 15 轮、Dropout 0.1；除特别说明，优化器为 AdamW，学习率 5×10⁻⁴ 或 10⁻³。")
sub("4.2　切块验证结果")
para("表 1 和图 2 给出消融。80/20 上，Base-E 为 0.230902，加入多症状路由后为 0.231511，加入 2% PMI 达 0.232804，"
     "融合 Qwen 最后 token 语义头后进一步达到 0.233715。最终融合提升整体、单症状和双症状，≥3 症状略降 0.002615，"
     "说明它主要改善多数短查询而非所有桶。75/25 上 v7 三阶段依次为 0.227390、0.228952、0.229521，趋势一致。")
b80, b75 = METRICS["protocols"]["block80"]["v7_pmi02"], METRICS["protocols"]["block75"]["v7_pmi02"]
base80, route80 = METRICS["protocols"]["block80"]["base_e"], METRICS["protocols"]["block80"]["v7_route_no_pmi"]
final80 = METRICS["protocols"]["block80"]["final_qwen_last50_single_seed_proxy"]
table(["方法（80/20 切块）", "整体", "1 症状", "2 症状", "≥3 症状"],
      [["Base-E（6 模型）", f"{base80['all']:.6f}", f"{base80['1']:.4f}", f"{base80['2']:.4f}", f"{base80['3_plus']:.4f}"],
       ["v7 路由（无 PMI）", f"{route80['all']:.6f}", f"{route80['1']:.4f}", f"{route80['2']:.4f}", f"{route80['3_plus']:.4f}"],
       ["v7 + 2% Qwen PMI", f"{b80['all']:.6f}", f"{b80['1']:.4f}", f"{b80['2']:.4f}", f"{b80['3_plus']:.4f}"],
       ["+ Qwen 最后 token 融合", f"{final80['all']:.6f}", f"{final80['1']:.4f}", f"{final80['2']:.4f}", f"{final80['3_plus']:.4f}"]],
      [6.4, 2.4, 2.4, 2.4, 2.4], 8.1, "表 1　80/20 切块各阶段 F1@5（n = 5,402）", best_row=3)
figure("fig2_results.png", 15.6, "图 2　最终模型的切块消融；右上角给出 75/25 切块整体指标")
sub("4.3　平台迭代与对比")
para("表 2 记录关键迭代。v5 的支持度门控线上仅 0.188331；v6 改为症状数路由后升至 0.190385；v7 双学习率路由加 2% PMI "
     "达到 0.191391。随后 Qwen 均值向量 30% 提升到 0.191971，最后 token 语义头 50% 进一步达到 0.192208，为最终最佳；"
     "12 头扩容回落至 0.192058，平台保留 6 头版本。")
table(["版本", "核心改动", "平台 F1@5", "相对基线", "结论"],
      [["v3", "双网络 + 先验/NB", "0.189906", "+8.97%", "旧版最佳"],
       ["v5", "支持度门控", "0.188331", "+8.07%", "线上负迁移"],
       ["v6", "症状数路由 + 5% PMI", "0.190385", "+9.25%", "方向正确"],
       ["v7", "双学习率路由，无 PMI", "0.190563", "+9.35%", "路由有效"],
       ["v7+2%PMI", "加入 2% 0.5B PMI", "0.191391", "+9.82%", "中间最佳"],
       ["v8-BCE", "额外 BCE 集成", "0.190846", "+9.51%", "负迁移"],
       ["v12-Qwen30", "Qwen 均值向量 30%", "0.191971", "+10.16%", "语义方向有效"],
       ["v13-Qwen50", "Qwen 最后 token 50%", "0.192208", "+10.29%", "最终最佳"],
       ["v14-12头", "Qwen 最后 token 扩到 12 头", "0.192058", "+10.21%", "未超最佳"]],
      [1.8, 5.7, 2.3, 2.2, 4.0], 8.1, "表 2　课程平台从 v3 到最终版的迭代记录", best_row=7)
figure("fig3_platform.png", 15.5, "图 3　平台迭代轨迹；最终最佳 0.192208，提升 10.29%")
sub("4.4　讨论")
para("实验揭示三点。第一，路由优于全局门控：v5 按支持度改权在线下降 0.001575，而 v7 按症状数选择专家稳定提升。"
     "第二，原始 logits 集成的价值来自不同学习率与特征块；额外 BCE 集成在线下降 0.000545，说明跨切块一致性比局部"
     "峰值重要。第三，弱化 PMI 有效且 Qwen 隐状态提供新信息：PMI 在 2% 时为 0.191391，Qwen 均值向量 30% 到 "
     "0.191971，最后 token 语义头 50% 达 0.192208；扩容 12 头反而回落，说明增益来自互补语义而非成员数量。")
para("局限在于只获平台总分，无法逐样本定位误差；75/25 与 80/20 只能近似线上偏移；Qwen2.5-0.5B 知识有限，1.5B "
     "PMI 未超过 0.5B。后续可对 Top-50 候选训练列表重排器，按症状频率连续调节 PMI，并用多块折外校准增强鲁棒性。")
figure("fig4_rank.png", 11.4, "图 4　最终课程平台记录：最佳 0.192208，第 61 名，提升 10.29%")

heading("五、总结")
para("本文完成了最终可复现的中药 Top-5 推荐方案：以症状数路由选择 Base-E 或多症状专家，以两类特征、两种学习率的"
     "原始 logits 集成提高鲁棒性，用 2% Qwen 零样本 PMI 与 50% Qwen 最后 token 语义头补充泛化知识。切块 F1@5 "
     "为 0.233715（最终语义融合的单种子代理），平台最佳 0.192208，相对基线提升 10.29%，排名第 61。")
heading("六、致谢")
para("感谢课程组提供数据、基线代码与竞赛平台，感谢助教李慧钰在数据、平台与提交规则上的解答。")
heading("参考文献")
for ref in [
    "[1] Yang Y, Rao Y, Yu M, Kang Y. Multi-layer information fusion based on graph convolutional network for "
    "knowledge-driven herb recommendation. Neural Networks, 2022, 146: 1-10.",
    "[2] He X, Liao L, Zhang H, et al. Neural Collaborative Filtering. WWW, 2017: 173-182.",
    "[3] Rendle S, Freudenthaler C, Gantner Z, Thieme L S. BPR: Bayesian Personalized Ranking from Implicit "
    "Feedback. UAI, 2009: 452-461.",
    "[4] Xiao S, Liu Z, Zhang P, Muennighoff N. C-Pack: Packed Resources for General Chinese Embeddings. "
    "SIGIR, 2024: 641-649.",
    "[5] Liu C C, Yao H R, Chang D C, Frieder O. TreatRAG: A Framework for Personalized Treatment Recommendation. "
    "RecSys, 2025: 690-695.",
]:
    para(ref, 8.8, False, "left", False, before=0, after=1, line=1.15)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
all_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
    c.text for t in doc.tables for r in t.rows for c in r.cells
)
cn = len(re.findall(r"[\u4e00-\u9fff]", all_text)); tokens = len(re.findall(r"[A-Za-z0-9]+(?:[.@_-][A-Za-z0-9]+)*", all_text))
print(f"已保存 {OUT}")
print(f"保守计数：汉字 {cn} + 英文/数字词 {tokens} = {cn + tokens}（模板要求 ≤3000）")
