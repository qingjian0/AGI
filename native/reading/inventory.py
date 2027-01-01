from pathlib import Path
import csv,re,itertools
d=Path(__file__).resolve().parent
groups={}
for p in sorted(d.glob('joint*.md')):
    a,b=map(int,re.match(r'joint(\d+)-(\d+)',p.name).groups())
    groups[p.name]=(a,b)
books=(d.parent/'books/answers21.md').read_text()
assert '第961课' in books.split('## A513\n')[1].split('## A514')[0][:100]
assert '第665–856课' in (d.parent/'books/answers20.md').read_text().split('## A497\n')[1][:100]
groups['../books/answers20.md#a497']=(665,856)
shared='../../native-cognition-1078/144-145.md'
body=(d/shared).read_text()
assert all(f'## 第{i}课｜' in body for i in (144,145))
groups[shared]=(144,145)
rows=[]
for n in range(1,1213):
    single=d/f'answer{n:04}.md'
    if n==33 and (d/'answer0033_recovered.md').exists(): single=d/'answer0033_recovered.md'
    link=single.name if single.exists() else '../books/answers21.md#a513' if n==961 else ''
    if n==35 and (d/'answer0035-cont.md').exists(): link+=' answer0035-cont.md'
    joint=[k for k,(a,b) in groups.items() if a<=n<=b]
    page=f'../../native-cognition-1078/lessons/{n:04}.md' if n<=1078 else f'../auto-courses/new/{n}.md'
    assert (d/page).exists()
    state='单课文字有断口' if n==120 or (n==33 and single.name=='answer0033.md') else '单课文字' if link else '仅联合回答' if joint else '未定位回答'
    rows.append([n,state,link,' '.join(joint),page])
with (d/'inventory.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['课号','回答归类','单课文字','联合回答','课页'])
    w.writerows(rows)
s='# 第1–1212课回答文字核查\n\n[逐课来源表](inventory.csv)中的路径相对本目录。按单课优先归类，重叠的联合回答仍列在来源表中。\n\n'
for key in ['单课文字','单课文字有断口','仅联合回答','未定位回答']:
    ids=[r[0] for r in rows if r[1]==key]
    ranges=[]
    for _,g in itertools.groupby(enumerate(ids),lambda t:t[1]-t[0]):
        a=[v for _,v in g]
        ranges.append(str(a[0]) if len(a)==1 else f'{a[0]}–{a[-1]}')
    s+=f'## {key} · {len(ids)}课\n\n'+'、'.join(ranges)+'\n\n'
s+='''[缺口交付导航](gaps.md) · [第144–145课共同原答](../../native-cognition-1078/144-145.md)。第144课同时保留独立版本。第146、147课现已有单课原答。

## 核查口径

以 reading 中按消息定位的单课和联合回答为基础，另补回答册中的[第961课 A513](../books/answers21.md#a513)与[第665–856课 A497](../books/answers20.md#a497)。后者超过 rebuild.py 原有的区间长度限制。全历史回顾、实验报告、源码和自动生成的课程索引不计为原始问答。联合标题覆盖某课，不保证正文逐课展开。

[第33课原片段](answer0033.md)有历史断口；[连续分页恢复](answer0033_recovered.md)已补齐该消息。第120课可见回答由第二节开始，仍保留前段缺口。[恢复批次](recovery_20270101.md)明确区分同号手动与自动谱系。其他单课文字也未经完整聊天导出逐字对照。未定位表示这些来源中尚未匹配，不能据此判断原回答是否存在或已丢失。课页可用于追查报告和实验。运行 python inventory.py 可复建这份固定范围的索引。
'''
(d/'inventory.md').write_text(s)
