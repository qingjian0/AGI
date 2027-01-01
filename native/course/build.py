from pathlib import Path
import os,re,csv,collections,json
D=Path(__file__).resolve().parent
os.chdir(D)
lookup=json.loads(Path('links.json').read_text())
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
  n=Path(url).name
  if n=="[私有引用已移除]" and "native_cognition_338_360_results.csv" in m.string[m.start()-45:m.start()]:n="native_cognition_338_360_results.csv"
  if n in lookup:return ']('+lookup[n]+')'
  return ']（旧链接未核实）'
 return re.sub(r'\]\(([^)\n]+)\)',link,s.strip())
titles={250: '因果识别、主动实验与反事实', 261: '从解析求解走向联合学习', 262: '记忆机制与历史复核', 263: '概率更新与记忆时间尺度', 264: '联合记忆实验的复跑与反证', 265: '联合研发与历史复审', 266: '可学习结构生成与约束分解', 267: '规则切换与旧知识恢复', 268: '新规则验证与重新拟合', 269: '结构选择与跨任务迁移', 270: '分层竞争与主动选题', 271: '记忆窗口与环境返回', 272: '变化检测与记忆选择', 273: '从观察到行动的六灯世界', 274: '逐开关选择与反馈规划', 276: '连续频率搜索与库外规律', 277: '局部真值表与预测熵选题', 278: '世界模型的多场景复核', 280: '记忆扩容与旧统计量的一致性约束', 281: '联合结构与时间尺度竞争', 282: '统一训练、结构泛化与弱知识保护', 290: '条件门控与反例验证', 304: '真实变量引用与记忆读出', 286: '小型神经网络与持续学习', 287: '主动取证和结构修复', 288: '残差驱动的局部结构扩展', 289: '等候选预算下的中心搜索', 291: '冻结旧网络与局部残差修复', 292: '知识调用与任务混淆', 293: '未知规律拒绝', 294: '环境变化下的动态校准', 295: '未知噪声估计', 296: '相关证据与重复观测', 297: '隐藏来源下的主动取证', 298: '联合估计来源可靠性与独立性', 299: '神经选源策略', 300: '可学习非线性基函数', 301: '持久化与跨任务检索', 302: '跨折确认与负迁移'}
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
 title=titles.get(i,title)
 page=f'{i:03}.md' 
 nav=f'[课程目录](README.md) · 旧课号 {label} · {kind} · {links}'
 Path(page).write_text(f'# 新编第{i}课\n\n{nav}\n\n---\n\n{body}\n\n---\n\n'+(f'[下一课]({i+1:03}.md)' if i<len(groups) else '[下一课](316.md)')+'\n')
 index.append(f'|[{i}]({page})|{label}|{kind}|{title}|')
 for n in nums:back[n].append(i)
assert sorted(back)==list(range(1,1233))
with open('对应表.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['旧课号','新课号（可多项）'])
 for n in sorted(back):w.writerow([n,' / '.join(map(str,back[n]))])
continuations=[]
for page in sorted(Path('.').glob('[0-9][0-9][0-9].md')):
 n=int(page.stem)
 if n<=len(index):continue
 title=page.read_text().splitlines()[0].strip('# ').split('｜',1)[-1].replace('|','／')
 continuations.append(f'|[{n}]({page.name})|新增|续研|{title}|')
latest=int(continuations[-1].split(']')[0].split('[')[-1]) if continuations else len(index)
Path('README.md').write_text(f"""# 原生认知课程合编本

[最新课程第{latest}课]({latest:03}.md) · [找回的附件](archive.md) · [研读指南](guide.md) · [从第一课读起](001.md) · [旧课号反查](对应表.csv) · [原始档案](../reading/README.md)

原有1232个编号合编为{len(index)}课。每份联合回答集中讲一次，单课续答与正文合并。同号不同研究分别保留，反查表允许一对多。阅读时以页首新编号为准，正文中的编号沿用历史记录。

每课保留来源正文，清理存档外框和失效链接。历史说法和当时成绩请结合[复审记录](../reading/README.md)阅读。第120课开头为依据源码补写的教学内容。第315课采用第1213–1232课联合研究报告。未核实的旧附件仍需追查。运行 python build.py 可从仓库档案重建本版。

|新课|旧课|来源类型|主题或开头摘录|
|---|---|---|---|
"""+'\n'.join(index+continuations)+'\n')
print(len(index))
