"""按官方模板（Template+for+final+project.doc）重写课程设计报告。

模板硬性要求：
  * 结构固定为 一、引言 / 二、相关工作 / 三、所提出方案 / 四、实验结果 / 五、总结 / 六、致谢 / 参考文献
  * 第三节需含 Problem formulation / Algorithm design / Diagram / Pseudo-code
  * 第四节需含 Experimental design / Comparisons（强基线 + 本文退化变体）/ Discussions
  * 正文 3000 字以内（按 Word「字数」统计，含英文词）
  * 参考文献真实可查，不虚构
运行：python make_report.py   （随后用 Word 导出 PDF）
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(r'C:\zy\WEB\herb_fusion')
FIG = ROOT / 'figs'
OUT = Path(r'C:\zy\WEB\课程设计报告_中药处方推荐.docx')

doc = Document()

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.7)
sec.top_margin = sec.bottom_margin = Cm(2.4)

style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_before = Pt(0)
style.paragraph_format.space_after = Pt(0)


def para(text='', size=10.5, bold=False, align='left', indent=True, font='宋体',
         space_before=0, space_after=0, line=1.5):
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
    return p


def heading(text):
    p = para(text, size=12, bold=True, font='黑体', indent=False,
             space_before=10, space_after=4, line=1.4)
    p.paragraph_format.keep_with_next = True
    return p


def sub(text):
    p = para(text, size=10.5, bold=True, indent=False, font='黑体',
             space_before=5, space_after=2)
    p.paragraph_format.keep_with_next = True
    return p


def caption(text):
    return para(text, size=9, align='center', indent=False, font='黑体',
                space_before=2, space_after=8)


def figure(name, width=14.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))


def table(header, rows, widths=None, fs=8.8):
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
            r.font.size = Pt(fs)
            r.font.name = 'Times New Roman'
            r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(trPr.makeelement(qn('w:cantSplit'), {}))
        if ri < len(t.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    return t


def code(lines):
    for ln in lines:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.1
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.left_indent = Cm(0.5)
        r = p.add_run(ln)
        r.font.size = Pt(8.5)
        r.font.name = 'Consolas'
        r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


# ==================== 封面 ====================
para('', size=10.5)
para('课程设计报告', size=26, bold=True, align='center', indent=False, font='黑体', space_before=34)
para('2026 年秋季学期', size=14, align='center', indent=False, font='黑体', space_after=40)

info = [('课程名称', 'WEB搜索与推荐系统导论'), ('课程代码', 'C402005B'),
        ('学    号', '26126128'), ('学生姓名', '李春阳'),
        ('指导教师', '邬俊'), ('提交日期', '2026 年 12 月 17 日')]
for k, v in info:
    para(f'{k}　　{v}', size=12, indent=False, align='center', font='宋体', space_after=6)

para('代码链接：https://github.com/shibazi21/herb-recommendation-2026', size=11,
     indent=False, align='center', space_before=52)
doc.add_page_break()

# ==================== 正文 ====================
para('面向中药处方推荐的症状—药材概率打分模型', size=16, bold=True, align='center',
     indent=False, font='黑体', space_after=12)

heading('一、引言')
para('要解决的问题是：给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，按记录宏平均的 F1@5 评价。'
     '数据含 33,765 条处方（训练 27,012、测试 6,753）与 390 个症状，平均每条 1.48 个症状、6.5 味药；'
     '除症状外无患者画像、证候与剂量，问题实质是估计 P(h|S)。', align='justify')
para('所提方案为“两个单隐层多标签分支 + 症状先验 + 朴素贝叶斯”的线性融合：分支 C 以症状多热为输入，'
     '分支 E 再拼 805 维先验特征，各取 3 种子行内标准化平均，按 1∶1∶0.1∶0.2 融合。', align='justify')
para('特点与优势有三。一是发现训练集与测试集按 user_id 整块切分而非随机抽样，'
     '证明随机划分使本地指标虚高约 28%，据此建立与榜单稳定对齐（系数 0.81~0.83）的切块协议。'
     '二是在解码层面证明 F1@5 关于入选集合线性，逐药取前 5 即期望最优，排除集合级重排等整类方向。'
     '三是用 30 余组实验界定边界：单症状记录占 69.1%，其条件概率已逼近经验频率的噪声下限。', align='justify')
para('结果为：本地切块集 F1@5 达 0.2341，平台 0.18991，榜单提升列 8.97%，排名第 66。', align='justify')

heading('二、相关工作')
para('路线之一为知识图谱与图神经网络：Yang 等将药材药性构造成知识图谱，以多层图卷积融合症状与药材表示，'
     'F1@5 较基线提升 12.0%[1]；其收益依赖药性、归经等辅助知识，本数据不含这些字段，'
     '可构造的边只有稀疏的“症状—药材”共现。路线之二是隐式反馈的协同过滤与双塔打分，NCF[2]、BPR[3] 为代表，'
     '课程基线即此类，用 ID 嵌入加药名语义向量[5] 做内积；症状侧仅 390 个取值，ID 嵌入缺可分信息，易拟合噪声。'
     '路线之三是大模型，TreatRAG[4] 检索相似病例增强大模型用药预测，依赖结构化病历，本任务无此输入。', align='justify')
para('与之相比，本文不引入外部知识，把“症状多热 → 药材概率”直接当作多标签分类，'
     '以一层隐层刻画症状组合的非线性交互、以集成削减方差，并保留闭式统计量作为可解释下界。'
     '更重要的差异在实验方法：已有工作多报告随机划分下的指标，'
     '本文指出在整块切分的数据上该口径不可用，并给出可迁移的替代协议。', align='justify')
heading('三、所提出方案')
sub('3.1　问题形式化')
para('记训练集为 {(S, G)}，S 为症状集合、G 为正例药材集合，需输出有序列表 R（|R| = 5）。'
     '单条记录 F1@5 = 2h/(5+|G|)，h 为命中数；因 |G| 在预测时固定，'
     'E[F1@5] = [2/(5+|G|)] × Σ p_h（h 取遍 R）。'
     '该式关于入选集合线性，故按 p_h 降序取前 5 即精确最优，覆盖率与多样性重排严格无收益，'
     '全部改进只能落在 p_h 的估计精度上。', align='justify')

sub('3.2　验证协议')
para('审计发现训练集 user_id 为 0~27011、测试集为 27012~33764，首尾相接且不重叠；'
     '编号相邻两条处方的药材集合 Jaccard 相似度平均 0.135，随机配对仅 0.038。'
     '随机划分令验证样本的近邻同时进入训练集：随机划分下为 0.2381，'
     '改按编号切块后降至 0.2250，与平台 0.18588 的关系吻合。'
     '后续对比均在该切块上进行并固定种子。', align='justify')

sub('3.3　算法设计')
para('分支 C：症状多热 x ∈ {0,1}³⁹⁰ 经 W₁(390×512)、ReLU、Dropout(0.2) 与 W₂(512×805) 得 805 维打分，'
     '以 sigmoid 加二元交叉熵训练，Adam（3×10⁻³）、batch 256、80 轮，参数约 0.61 M。'
     '分支 E 结构相同，输入再拼 805 维行归一化先验特征，使隐层只学一阶统计之外的部分，参数约 1.03 M。'
     '两分支各用种子 7、17、27 训练，推理时行内 z-score 后平均，避免单网络独占排序。', align='justify')
para('两项闭式统计量：症状先验以加一平滑估计 P(h|s) = (c+α)/(n+α·805)（α = 0.1），并按 IDF 抑制高频症状；'
     '朴素贝叶斯项为 log P(h) + Σ log[P(s|h)/P(s)]。融合权重由 625 组网格搜索确定，'
     '最优即 (1, 1, 0.1, 0.2)。结构见图 1，流程见算法 1。', align='justify')

figure('fig2_arch.png', 14.8)
caption('图 1　本文方案整体结构（虚线框为闭式统计项）')

code([
    'Algorithm 1  Train & Predict(S_train, G_train, S_query)',
    ' 1  c <- S_train^T . G_train             # 390x805 共现计数',
    ' 2  for b in {C, E}:                     # E 额外拼 805 维行归一化先验',
    ' 3      for seed in {7, 17, 27}:',
    ' 4          theta <- Adam(BCE(MLP(x_b; 512, dropout 0.2), G_train), 3e-3, 80 ep)',
    ' 5      z_b <- rowwise_zscore(mean_seed(MLP_theta(x_b_query)))',
    ' 6  score <- z_C + z_E + 0.1*z_prior + 0.2*z_nb   # 见式 (1) 两项闭式统计',
    ' 7  return Top-5(score)                  # 同分按药材 ID 升序，输出唯一',
])
caption('算法 1　训练与推理流程')
para('全流程纯 NumPy 实现，单模型 CPU 训练约 40 秒，六网络全量训练约 7 分钟；'
     'fusion_v3.py 的 --mode holdout 与 --mode final 可分别复现本地指标与提交文件。', align='justify')

heading('四、实验结果')
sub('4.1　实验设计')
para('划分为训练 0~21609（21,610 条）、验证 21610~27011（5,402 条）。验证集处方长 6.642，'
     '症状数分布为 1 个 69.1%、2 个 20.0%、3 个及以上 10.8%。'
     '各方法同划分同种子比较，配置与指标写入 result/；提交文件由全量训练生成，共 6,753 行，'
     '已校验覆盖全部测试用户、每行 5 味互异。', align='justify')

sub('4.2　对比结果')
para('表 1 为与强基线及本文退化变体的对比。热门 Top-5（训练集频次最高的 5 味）得 0.1749，'
     '与官方基线 0.17427 几乎一致，可作“零信息”参照；无参数的症状先验达 0.2211，'
     '说明症状与药材存在很强的一阶关联；朴素贝叶斯为 0.2255；仅保留神经双分支为 0.2329；'
     '完整方案 0.2341，较热门基线高 33.8%、较先验高 5.9%。', align='justify')
table(['方法', 'F1@5', '1 症状', '2 症状', '≥3 症状'],
      [['热门 Top-5', '0.1749', '0.1688', '0.1880', '0.1893'],
       ['症状先验（无参数）', '0.2211', '0.2149', '0.2380', '0.2295'],
       ['朴素贝叶斯', '0.2255', '0.2154', '0.2459', '0.2524'],
       ['仅神经双分支 C+E', '0.2329', '0.2197', '0.2563', '0.2730'],
       ['本文方案 C+E+两项统计', '0.2341', '0.2205', '0.2582', '0.2757']],
      widths=[6.0, 2.4, 2.4, 2.4, 2.4])
caption('表 1　各方法在切块验证集（5,402 条）上的 F1@5')
para('表 2 为三次平台提交。v1 在随机划分下调参，本地 0.2250 对应平台 0.18588；'
     'v2 加入“编号邻域核”，本地看似更强，平台仅 0.17496，反低于基线；'
     'v3 改用切块协议调参，本地 0.2341 对应 0.18991，提升 8.97%、排名第 66。'
     '折算系数依次为 0.826、不可用、0.811——只要验证协议与线上切分一致，'
     '离线提升即按约 1∶1 传递到榜单。', align='justify')
table(['提交', '方案', '本地 F1@5', '平台分数', '提升', '折损系数'],
      [['v1', '单分支 + 5 种子（随机划分调参）', '0.2250', '0.18588', '+6.66%', '0.826'],
       ['v2', '增加编号邻域核', '随机口径虚高', '0.17496', '−0.14%', '不可用'],
       ['v3', '本文方案（切块协议调参）', '0.2341', '0.18991', '+8.97%', '0.811']],
      widths=[1.6, 7.2, 3.0, 2.6, 2.2, 2.0])
caption('表 2　平台提交记录（提升列以 0.17427 为分母，榜单截至 2026-12-20 23:59）')
para('图 3 为榜单摘录：本人最好 0.18991 列第 66；助教提交的 baseline 为 0.19184，'
     '与本文仅差 0.002，小于标准误 ±0.006，二者不可区分。', align='justify')
figure('fig5_rank.png', 11.8)
caption('图 3　平台排行榜（2026-12-17）：第 50 位为 baseline，第 66 位为本人')

sub('4.3　讨论')
para('分桶结果显示：在占 69.1% 的单症状记录上，本文方案（0.2205）与无参数先验（0.2149）仅差 0.0056；'
     '优势全部来自 2 症状与 ≥3 症状两组，分别比先验高 0.0202 与 0.0462。'
     '隐层真正起作用处是症状组合。', align='justify')
figure('fig3_v3.png', 14.4)
caption('图 2　各方法整体与按症状个数分组的 F1@5')
para('同一协议下另检验五类共 30 余组改进，均未超过 0.2341：低秩分解'
     '（PPMI+SVD 0.0138）、非负矩阵分解（0.204~0.208）、'
     'LightGBM 排序（0.2266 / 0.2288[6]）、药材共现图传播与药名语义平滑（0.211~0.233）、'
     '症状共现核池化（0.2029，邻居越多越差）。', align='justify')
para('三者共指一点。其一，单症状桶内“用模型”不优于“直接查表”：该桶每症状平均仅 45 条样本，'
     '估 805 维分布时前 5 名排序易被抽样波动打乱，任何池化都在引入偏差——'
     '共现核邻居数 5.5→15.3、分数 0.2029→0.1746 即为证据。'
     '其二，药名语义平滑方向性错误：黄芩、黄连、黄柏名字相近、功效同类，临床恰择一使用，'
     '按相似度传播只会把一味的分数抄给其替代品。其三，排序损失优化列表内相对次序，'
     '而本指标要求跨记录的边缘概率校准。', align='justify')
para('据此给出上界判断：若 2 症状与多症状两组各再提升 10%，整体仅由 0.2341 升至约 0.2415；'
     '要到 0.245 需单症状桶由 0.2205 跳到 0.240，在 45 条样本的精度下无法实现。'
     '按测试集症状分布加权，本文期望值 0.2359、对应平台约 0.191，与实际相差不足 0.002，'
     '说明已处于“仅用症状字段”这一信息通道的实用上限附近。', align='justify')


heading('五、总结')
para('本文完成三项工作：审计出数据按 user_id 整块切分，建立与榜单稳定对齐的切块协议；'
     '提出两分支网络加两项闭式统计的融合方案，本地 0.2341、平台 0.18991（+8.97%）；'
     '以 30 余组负结果界定边界。', align='justify')
para('有待改进之处：一是外部知识未能奏效，已用中药大辞典 12,163 味药材的主治正文构建症状—药材先验，'
     '单独仅 0.0646、融合后单调下降，说明清单式知识与处方频率分布不匹配，'
     '未来更需要结构化的症状—处方医案；二是验证集仅 5,402 条、标准误约 ±0.006，与多数改进的效应量同量级，'
     '宜改用多折切块交叉验证并做显著性检验；三是仅做 Top-5 排序，未涉及剂量与配比。', align='justify')

heading('六、致谢')
para('感谢助教李慧钰解答数据与平台问题，感谢课程组提供基线代码与评测脚本。',
     align='justify')

heading('参考文献')
refs = [
    '[1] Yang Y, Rao Y, Yu M, Kang Y. Multi-layer information fusion based on graph convolutional '
    'network for knowledge-driven herb recommendation. Neural Networks, 2022, 146: 1-10.',
    '[2] He X, Liao L, Zhang H, et al. Neural Collaborative Filtering. WWW, 2017: 173-182.',
    '[3] Rendle S, Freudenthaler C, Gantner Z, Thieme L S. BPR: Bayesian Personalized Ranking from '
    'Implicit Feedback. UAI, 2009: 452-461.',
    '[4] Liu C C, Yao H R, Chang D C, Frieder O. TreatRAG: A Framework for Personalized Treatment '
    'Recommendation. RecSys, 2025: 690-695.',
    '[5] Xiao S, Liu Z, Zhang P, Muennighoff N. C-Pack: Packed Resources for General Chinese '
    'Embeddings. SIGIR, 2024: 641-649.',
    '[6] Ke G, Meng Q, Finley T, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. '
    'NIPS, 2017: 3146-3154.',
]
for r in refs:
    para(r, size=9, indent=False, align='justify', line=1.25, space_after=2)

doc.save(OUT)

body = ''.join(p.text for p in doc.paragraphs)
tbl = ''
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            tbl += cell.text
cn = len(re.findall(r'[\u4e00-\u9fff]', body)) + len(re.findall(r'[\u4e00-\u9fff]', tbl))
print(f'已保存 {OUT}')
print(f'中文汉字 {cn}')