from pathlib import Path
import os,re,csv,collections
D=Path(__file__).resolve().parent
os.chdir(D)
R=D.parent/'reading'
groups=collections.defaultdict(list)
for n,_,solo,joint,_ in list(csv.reader(open(R/'inventory.csv')))[1:]:
 for source in [solo,*joint.split()]:
  if source:groups[source].append(int(n))
report='../reports/native_cognition_1213_1232_review.md'
groups[report]=list(range(1213,1233))
def read(p):
 name,_,anchor=p.partition('#')
 s=(R/name).read_text()
 if anchor:s=s.split('## '+anchor.upper()+'\n')[1].split('\n## A')[0]
 if s.startswith('历史原答恢复'):s=s.split('\n\n',3)[3]
 s=re.sub(r'(?m)^片段终点 .*?$|^~~~~~~~~(?:text)? *$','',s)
 def link(m):
  url=m[1]
  if url.startswith(('https://','http://','#')):return m[0]
  path=(R/name).parent/url.split('#')[0]
  if path.is_file():return ']('+os.path.relpath(path,D)+')'
  return ']（旧链接未核实）'
 return re.sub(r'\]\(([^)\n]+)\)',link,s.strip())
index=[]; back=collections.defaultdict(list)
for i,(src,nums) in enumerate(sorted(groups.items(),key=lambda x:(x[1][0],len(x[1]))),1):
 a,b=nums[0],nums[-1]
 label=str(a) if a==b else f'{a}–{b}'
 body='\n\n'.join(read(p) for p in src.split())
 if a==120:body=Path('补写120.md').read_text()+'\n\n---\n\n以下接历史存档。\n\n'+body
 assert len(body)>100,(src,len(body))
 title=next((x.strip('# *') for x in body.splitlines() if re.match(r'^#{1,3} .*课',x) and len(x)<90),'')
 title=re.sub(r'^.*?第[一二三四五六七八九十百零0-9–—至 -]+课[：｜ ·]*','',title)
 if not title or len(title)<4:title=next((x.strip('# *>')[:42] for x in body.splitlines() if len(x)>16 and not x.startswith(('|','[','日期','片段'))),'研究记录')
 title=title.replace('|','／').replace('*','')
 if a==120:title='变量绑定如何迁移到未见组合'
 if a==1213:title='未知符号的坐标形成与证据污染'
 kind='联合报告' if src==report else '单课' if a==b else '自动联合' if 'auto' in src else '联合'
 links=' · '.join(f'[来源{j}](../reading/{p})' for j,p in enumerate(src.split(),1))
 for folder in ('../reports','../../native-cognition/reports'):
  file=Path(folder)/f'native_cognition_{a}_{b}_review.md'
  if not file.exists():file=Path(folder)/f'native_cognition_{a}_{b}.md'
  if file.exists() and a!=1213:
   links+=f' · [详细报告]({file})'
   if a>=983:title=file.read_text().splitlines()[0].strip('# ').split('｜')[-1]
   break
 page=f'{i:03}.md' 
 nav=f'[课程目录](README.md) · 旧课号 {label} · {kind} · {links}'
 Path(page).write_text(f'# 新编第{i}课\n\n{nav}\n\n---\n\n{body}\n\n---\n\n'+(f'[下一课]({i+1:03}.md)' if i<len(groups) else '[返回目录](README.md)')+'\n')
 index.append(f'|[{i}]({page})|{label}|{kind}|{title}|')
 for n in nums:back[n].append(i)
assert sorted(back)==list(range(1,1233))
with open('对应表.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['旧课号','新课号（可多项）'])
 for n in sorted(back):w.writerow([n,' / '.join(map(str,back[n]))])
Path('README.md').write_text(f"""# 原生认知课程合编本

[从第一课读起](001.md) · [旧课号反查](对应表.csv) · [原始档案](../reading/README.md)

原有1232个编号合编为{len(index)}课。每份联合回答集中讲一次，单课续答与正文合并。同号不同研究分别保留，反查表允许一对多。阅读时以页首新编号为准，正文中的编号沿用历史记录。

每课保留来源正文，清理存档外框和失效链接。历史说法和当时成绩请结合[复审记录](../reading/README.md)阅读。第120课开头为依据源码补写的教学内容。最后一课采用第1213–1232课联合研究报告。未核实的旧附件仍需追查。运行 python build.py 可从仓库档案重建本版。

|新课|旧课|来源类型|主题或开头摘录|
|---|---|---|---|
"""+'\n'.join(index)+'\n')
print(len(index))
