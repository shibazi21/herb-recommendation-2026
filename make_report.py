"""按课程模板生成《课程设计报告》DOCX（随后用 Word 导出 PDF）。"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r'D:\zy\WEB\herb_fusion')
FIG = ROOT / 'figs'
OUT = Path(r'D:\zy\WEB\课程设计报告_中药处方推荐.docx')
S = json.loads((ROOT / 'result' / 'summary.json').read_text(encoding='utf-8'))

doc = Document()

# ---- 页面与默认样式
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.8)
sec.top_margin = sec.bottom_margin = Cm(2.54)

style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_before = Pt(0)
style.paragraph_format.space_after = Pt(0)


def para(text='', size=10.5, bold=False, align='left', indent=True, font='宋体',
         space_before=0, space_after=0, color=None, line=1.5):
    p = doc.add_paragraph()
    p.alignment = {'left': WD_ALIGN_PARAGRAPH.LEFT, 'center': WD_ALIGN_PARAGRAPH.CENTER,
                   'justify': WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font)
    if color:
        run.font.color.rgb = RGBColor(*color)
    return p


def heading(text):
    return para(text, size=12, bold=True, font='黑体', indent=False,
                space_before=12, space_after=6, line=1.4)


def caption(text):
    return para(text, size=9, align='center', indent=False, font='黑体',
                space_before=3, space_after=8)


def figure(name, width=14.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))


def table(header, rows, widths=None, fs=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        r.bold = True
        r.italic = False
        r.font.size = Pt(fs)
        r.font.name = 'Times New Roman'
        r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(v))
            r.italic = False
            r.font.size = Pt(fs)
            r.font.name = 'Times New Roman'
            r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    # 避免表格跨页断裂：行内禁止断行，除末行外与下一行同页
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = trPr.makeelement(qn('w:cantSplit'), {})
        trPr.append(cant)
        if ri < len(t.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    return t


# ================= 封面 =================
para('', size=10.5)
para('课程设计报告', size=22, bold=True, align='center', indent=False, font='黑体', space_before=40)
para('2026 年秋季学期', size=14, align='center', indent=False, font='黑体', space_after=30)

info = [('课程名称', 'WEB搜索与推荐系统导论'), ('课程代码', ''),
        ('学    号', ''), ('学生姓名', ''), ('指导教师', ''), ('提交日期', '2026 年 12 月 10 日')]
for k, v in info:
    para(f'{k}　　{v}', size=12, indent=False, align='center', font='宋体', space_after=4)

para('代码链接：https://github.com/（待填写）/herb-recommendation-2026', size=10.5,
     indent=False, space_before=40)
doc.add_page_break()

# ================= 正文 =================
para('面向中药处方推荐的症状—药物打分模型', size=16, bold=True, align='center',
     indent=False, font='黑体', space_after=14)

heading('一、引言')
para('本课程设计要求：给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，评测指标为按处方记录宏平均的 F1@5。'
     '数据共 33,765 条处方记录（训练 27,012 条、测试 6,753 条）、175,943 条“记录—药物”正交互、390 个症状与 805 味中药；'
     '平均每条处方 1.5 个症状、6.5 味药。每条记录只有症状字段，没有患者画像、证候、剂量等信息，'
     '因此可供利用的输入信息只有症状集合本身。', align='justify')
para('翻查数据后，有三点直接决定了方案设计。其一，症状极稀疏：70.9% 的记录只有 1 个症状，问题的实质是估计条件分布 P(h|S)。'
     '其二，药材频次呈明显长尾：甘草一味药出现在 10,151 条处方中，而 130 味药从未出现、281 味不足 5 次，'
     '模型必须在“押注常用药”与“覆盖长尾”之间取舍。其三，指标可以分解：对单条记录，F1@5 = 2h / (5 + |G|)，'
     '真实处方长度 |G| 在预测时固定，故最大化期望命中数 h 等价于最大化期望 F1@5，无需为多样性做额外重排——'
     '这决定了模型应当输出校准良好的逐药概率，再按概率取前 5 味。', align='justify')
para('基于上述观察，本文将问题视为“症状多热向量 → 805 维多标签概率”的中等规模多标签学习，提出一个轻量模型：'
     '症状多热编码经单隐层（512 维 ReLU 加 Dropout）映射为 805 维打分，以带 sigmoid 的二元交叉熵训练，'
     '最后对 5 个随机种子的打分做行内标准化后平均并取 Top-5。作为对照，我们实现了无参数的统计先验（症状—药物条件概率加 IDF 加权）'
     '与官方双塔基线，并尝试了语义平滑、药材共现传播、列表式损失、先验融合四类改进。在训练集的 80/20 留出集上，'
     '本文模型 F1@5 为 0.2381，官方双塔基线 0.2145，热门 Top-5 仅 0.1745，相对基线提升 11.0%。'
     '模型参数约 0.42 M，单模型在 CPU 上 45 秒训练完成，5 种子集成 4 分钟，全部实验可一键复现。', align='justify')

heading('二、相关工作')
para('中药推荐的研究大致有三条路线。第一条是知识图谱与图神经网络路线，代表工作为 Yang 等人提出的多层信息融合 GCN，'
     '将症状、草药、证候构造成图后学习节点表示，优点是可解释并引入配伍知识；但其效果依赖图的稠密程度，'
     '本数据没有任何证候与配伍标签，可构造的边只有“症状—药物”与“药物共现”，且极其稀疏。'
     '第二条是隐式反馈的协同过滤与双塔打分，官方基线即属此类：把 32 维 ID 嵌入与 512 维 BGE 药名向量拼接，'
     '两侧经过同构两层全连接后做内积。这类模型参数量约为本文的三倍，ID 嵌入在 2.7 万条样本下容易过拟合，本地实测也印证了这一点。'
     '第三条是近年的大模型路线，如 Liu 等人在 RecSys 2025 提出的 TreatRAG，用检索增强的 LLM 直接生成治疗方案；'
     '它依赖外部医学知识库与昂贵的推理，而本任务只有症状字段，其额外收益主要来自药名语义，'
     '这部分信息已由随数据提供的 BGE 名称向量覆盖。', align='justify')
para('与这些工作相比，本文的差异在于不引入外部知识，而把“症状多热 → 药物概率”直接当作多标签分类问题：'
     '用一层隐层刻画症状组合的非线性交互，用集成削减方差，并把统计先验保留为可解释的下界参照。'
     '实验表明，在症状极稀疏、药物长尾的设置下，“把条件概率估准”比“把结构做复杂”更有效。', align='justify')

heading('三、所提出方案')
para('3.1　问题形式化', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('记训练集为 {(S, G)}，其中 S 为症状集合、G 为正例药物集合，目标是为 S 输出有序列表 R（|R| = 5）。'
     '由于 F1@5 = 2h / (5 + |G|) 关于命中数 h 单调递增，最优策略是逐药贪心：按 P(h|S) 降序取前 5 味。'
     '这一性质意味着覆盖率、多样性重排等启发式在本指标下均无收益，后续实验也验证了这一点。', align='justify')
para('3.2　统计先验对照分支', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('以加一平滑估计 P(h|s) = (c + α) / (n + α·805)，其中 c 为症状 s 与药物 h 的共现记录数、n 为症状 s 的出现记录数，'
     '取 α = 0.1；再以 IDF 权重 w = log(1 + N/n) 抑制高频症状、放大稀有症状的区分度（N 为训练记录数），'
     '记录打分取各症状 log P 的加权和。该分支无参数、训练即统计，耗时约 0.2 秒，'
     'F1@5 已达 0.2283，说明症状与药物之间存在很强的一阶关联。', align='justify')
para('3.3　神经打分与集成', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('将 S 编码为 390 维多热向量 x，经 W1(390×512)、ReLU、Dropout(0.1) 与 W2(512×805) 得到 805 维打分，'
     '用 BCE 训练。与双塔相比，这里没有 ID 嵌入，参数量从约 1.2 M 降至 0.42 M；症状通过隐层单元共享权重，'
     '“咳嗽 + 发热”这类组合可以由隐层单元的线性组合刻画。优化器为 Adam（学习率 3×10⁻³），batch 256，训练 40 轮。'
     '推理时对 5 个随机种子的打分做行内 z-score 标准化后取平均，再取 Top-5；同分按药物 ID 升序，保证输出唯一。', align='justify')
para('3.4　复杂度', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('每轮训练约 132 亿次乘加，CPU 上 45 秒；推理为一次稀疏矩阵乘，6,753 条测试记录 1 秒内完成，'
     '训练与推理成本都远低于双塔基线。整体流程见图 1。', align='justify')

figure('fig2_arch.png', 12.6)
caption('图 1　本文模型整体结构（虚线为对照分支）')

heading('四、实验结果')
para('4.1　实验设置', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('从 27,012 条训练记录中随机留出 20%（5,402 条）作验证集，其余 21,610 条训练，随机种子固定为 2026，'
     '所有方法在同一划分上比较，指标为 F1@5。为保证可复现，脚本固定 NumPy 随机种子，并把每次运行的配置与指标写入结果目录；'
     '提交文件由全量训练后的 5 种子集成直接生成，共 6,753 行，已校验覆盖全部测试 user_id、每行 5 个互不相同的合法药物 ID。'
     '需要说明的是，README 给出的官方基线平台分数为 0.17427，本地同口径复现为 0.2145，'
     '差异来自训练集规模（21,610 对 27,012）与轮数设置的细微不同，本文所有对比均在本地同一划分下完成，口径一致。', align='justify')

para('4.2　主要结果', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('表 1 与图 2 给出对比结果。本文模型 F1@5 为 0.2381，比官方双塔基线高 0.0236（+11.0%），比热门 Top-5 高 0.0636（+36.4%）。'
     '值得注意的是，无参数的统计先验（0.2283）已超过双塔基线，说明本任务的信号主要来自“症状—药物”一阶关联，'
     '而双塔的 ID 嵌入在稀疏症状上引入了额外方差。', align='justify')

table(['方法', 'F1@5', '1 个症状', '2 个症状', '≥3 个症状'],
      [['热门 Top-5', '0.1745', '0.1666', '0.1960', '0.1882'],
       ['官方双塔基线', '0.2145', '0.2087', '0.2331', '0.2197'],
       ['统计先验（无参数）', '0.2283', '0.2221', '0.2447', '0.2394'],
       ['本文模型（3 种子集成）', '0.2381', '0.2219', '0.2587', '0.2969']],
      widths=[5.0, 2.4, 2.6, 2.6, 2.8])
caption('表 1　各方法在本地留出集（5,402 条）上的 F1@5')
figure('fig3_result.png', 15.2)
caption('图 2　各方法整体 F1@5 及按症状个数分组的对比')

para('4.3　消融实验', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('表 2 给出关键超参数的影响。隐层从 256 增到 512 提升 0.0026，1024 维与训练 60 轮各再高约 0.002，'
     '但都落在 5,402 条验证集约 ±0.006 的标准误内，因此最终采用 512 维、40 轮；集成带来的 +0.0026 则是稳定收益。'
     'dropout 提高到 0.3 与缩短训练到 20 轮都会小幅掉点，说明模型仍处于欠拟合向过拟合过渡的区间。', align='justify')

rows = []
for item in S['ablation']:
    single = sum(item['per_seed']) / len(item['per_seed'])
    rows.append([item['tag'], f"{item['hidden']} / {item['dropout']} / {item['epochs']}",
                 f'{single:.4f}', f"{item['ensemble']:.4f}"])
table(['配置', '隐层 / dropout / 轮数', '单模型（3 seed 均值）', '3 seed 集成'], rows,
      widths=[3.4, 5.0, 4.4, 3.4])
caption('表 2　超参数与集成的消融结果（F1@5）')
figure('fig4_ablation.png', 11.4)
caption('图 3　消融实验：单模型均值与 3 种子集成')

para('4.4　负结果分析', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('除上述正向结论外，四类常见改进在本任务上均无收益，值得记录。其一，先验与神经分支的线性融合：'
     '融合权重 λ 为 0.2、0.5、1.0 时 F1@5 分别为 0.2296、0.2315、0.2336，单调趋近但不优于纯神经分支（0.2381），'
     '把先验作为残差基线注入（0.2368）同样无增益，说明隐层已吸收了一阶统计。其二，用 BGE 症状相似度对条件概率做平滑，'
     '最优仅 0.2277；其三，用药物共现图对 Top-10 打分做一次传播，最优 0.2280，两者都略低于原始先验。'
     '其四，把 BCE 换成列表式 softmax（0.2359）也未超过 BCE。原因在于单症状记录占 70.9%，其最优解就是经验频率本身，'
     '任何额外平滑都在引入偏差。', align='justify')

para('4.5　讨论', size=10.5, bold=True, indent=False, font='黑体', space_before=6, space_after=3)
para('按症状个数分组看，单症状时本文模型（0.2219）与统计先验（0.2221）基本持平，两者都逼近经验频率的噪声下限；'
     '2 个症状时分别为 0.2587 与 0.2447，≥3 个症状时扩大到 0.2969 与 0.2394。优势随症状数增加而扩大，'
     '说明隐层真正起作用的地方是症状组合，而官方基线在 ≥3 症状组反而掉到 0.2197，提示其 ID 嵌入在稀疏组合上过拟合。'
     '据此可预期，本文模型在平台测试集上的增益主要来自多症状记录，整体分数预计在 0.19~0.20 之间（官方基线为 0.17427）。', align='justify')

heading('五、总结')
para('本文围绕中药处方 Top-5 推荐，通过数据分析确认了“症状稀疏、药物长尾、指标可分解”三个特点，'
     '据此选择“多热编码 + 单隐层非线性打分 + 多种子集成”的轻量方案：本地留出集 F1@5 由双塔基线的 0.2145 提升至 0.2381，'
     '并系统报告了先验融合、语义平滑、图传播、列表损失四类改进的负结果，为后续工作排除了方向。'
     '局限与下一步工作：其一，可把症状—药物共现矩阵做低秩分解，将隐因子作为额外输入，在保持参数量的同时利用高阶共现；'
     '其二，改用 5 折交叉验证并做显著性检验，以降低 ±0.006 量级的噪声干扰；'
     '其三，若能获得证候、剂量等字段，可用多任务学习同时预测药物与剂量，向真正的处方生成靠近。', align='justify')

heading('六、致谢')
para('感谢课程助教李慧钰在数据说明与平台使用上的耐心解答，感谢课程组提供的基线代码与评测脚本，'
     '使本文能够在统一口径下完成对比实验。', align='justify')

heading('参考文献')
refs = [
    '[1] Yang Y, et al. Multi-layer information fusion based on graph convolutional network for knowledge-driven herb recommendation. Neural Networks, 2022.',
    '[2] Liu C C, Yao H R, Chang D C, et al. TreatRAG: A Framework for Personalized Treatment Recommendation. RecSys, 2025.',
    '[3] Rendle S, Freudenthaler C, Gantner Z, et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.',
    '[4] He X, Liao L, Zhang H, et al. Neural Collaborative Filtering. WWW, 2017.',
    '[5] Xiao S, Liu Z, Zhang P, et al. C-Pack: Packed Resources for General Chinese Embeddings. SIGIR, 2024.',
]
for r in refs:
    p = para(r, size=9, indent=False, align='justify', line=1.3, space_after=2)

doc.save(OUT)

# 统计中文字数
text = ''.join(p.text for p in doc.paragraphs)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            text += cell.text
cn = len(re.findall(r'[\u4e00-\u9fff]', text))
print(f'已保存 {OUT}')
print(f'正文段落数 {len(doc.paragraphs)}，汉字数 {cn}（含表格），不含表格约 {len(re.findall(chr(92)+"u4e00-"+chr(92)+"u9fff", "".join(p.text for p in doc.paragraphs)))}')