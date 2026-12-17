# -*- coding: utf-8 -*-
"""检查外部中药材主治数据与本任务词表的覆盖率。"""
import csv, re, collections
from pathlib import Path

DATA = Path(r'C:\zy\WEB\Herb_Recommendation_2026\data')
EXT = Path(r'C:\zy\WEB\ext\tcm_srx\traditional_Chinese_medicine-master')


def read_csv(p, enc='utf-8'):
    for e in (enc, 'utf-8-sig', 'gbk'):
        try:
            with open(p, encoding=e, newline='') as f:
                rdr = csv.DictReader(f)
                rows = []
                for r in rdr:
                    rows.append({(k.lstrip('\ufeff') if isinstance(k, str) else k): v
                                 for k, v in r.items()})
                return rows
        except UnicodeDecodeError:
            continue
    raise RuntimeError(p)


# 我们的词表
items = {}
with open(DATA / 'items.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        items[int(r['item_id'])] = r['herb_name'].strip()
syms = {}
with open(DATA / 'symptoms.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        syms[int(r['symptom_id'])] = r['symptom_name'].strip()
print('items', len(items), 'symptoms', len(syms))

# 外部：药材名 -> id
rows = read_csv(EXT / 'yaocai.csv')
print('yaocai rows', len(rows), list(rows[0].keys()))
name2id = {}
for r in rows:
    raw = r.get('yaocai', '') or ''
    # 去掉拼音与别名：截到第一个非汉字之前
    m = re.match(r'[^\u4e00-\u9fff]*([\u4e00-\u9fff]+)', raw)
    nm = m.group(1) if m else raw
    name2id.setdefault(nm, r.get('index:ID') or r.get(':ID'))
print('外部药材名', len(name2id), list(name2id.items())[:5])

cov = sum(1 for v in items.values() if v in name2id)
print(f'我们的药材被覆盖: {cov}/{len(items)} = {cov/len(items):.1%}')

# 外部：主治文本
zx_rows = read_csv(EXT / 'zhuzhi.csv')
print('zhuzhi rows', len(zx_rows), list(zx_rows[0].keys()))
zx = {}
for r in zx_rows:
    zx[r.get('index:ID')] = r.get('zhuzhi', '') or ''
print('主治条目', len(zx), '示例:', list(zx.values())[:2])

# 关联
rel = read_csv(EXT / 'yaocai_zhuzhi.csv')
herb2zx = collections.defaultdict(list)
for r in rel:
    hid = r.get(':START_ID'); zid = r.get(':END_ID')
    if zid in zx:
        herb2zx[hid].append(zx[zid])
print('有主治的药材数', len(herb2zx), '平均文本', round(sum(len(v) for v in herb2zx.values())/max(1,len(herb2zx)),1))

# 症状名在主治文本中的命中
hit = collections.Counter()
for name, hid in name2id.items():
    txt = ' '.join(herb2zx.get(hid, []))
    if not txt:
        continue
    for sname in set(syms.values()):
        if sname and sname in txt:
            hit[sname] += 1
print('被至少一味药命中的症状数', len(hit), '/', len(syms))
tot = 0
for sid, sname in syms.items():
    tot += min(hit.get(sname, 0), 200)
print('平均每症状命中', tot / len(syms))
print('命中最多:', hit.most_common(15))
