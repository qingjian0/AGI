from pathlib import Path
import json,zipfile,re,collections
root=Path('native-cognition-1078')
g=collections.defaultdict(list)
for p in sorted((root/'restored').glob('*/*review.zip')):
 z=zipfile.ZipFile(p)
 for n in z.namelist():
  if not n.endswith('jsonl'):continue
  for l in z.read(n).splitlines():
   x=json.loads(l)
   if x.get('role')=='assistant' and 'start_offset' in x:g[x['message_id']].append(x)
def cn(i):
 c='零一二三四五六七八九'
 if i<10:return c[i]
 if i<100:return (c[i//10] if i>=20 else '')+'十'+(c[i%10] if i%10 else '')
 return c[i//100]+'百'+(('零' if i%100<10 else '一' if i%100<20 else '')+cn(i%100) if i%100 else '')
num={cn(i):i for i in range(1,1000)}
rec=collections.defaultdict(list); skipped=[]
for j,a in enumerate(sorted(g.values(),key=lambda a:a[0]['created_at'])):
 s='';cuts=[]
 for x in sorted(a,key=lambda x:x['start_offset']):
  b,e=x['start_offset'],x['end_offset'];v=x['text']
  if len(s)<b and s:break
  if len(s)<b or len(v)!=e-b or s[b:e]!=v[:len(s[b:e])]:break
  if len(s)<e:s+=v[len(s)-b:];cuts.append(e)
 else:
  m=re.match(r'^\s*[#* ]*第\s*([0-9零一二三四五六七八九十百]+)\s*课(?!\s*[-至–—预])',s)
  if j==0 and '## 第一课：神经网络的学习原理' in s:i=1
  elif m:i=int(m[1]) if m[1].isdigit() else num.get(m[1],0)
  else:skipped.append((j,s[:25]));continue
  if i and s not in [v[0] for v in rec[i]]:rec[i].append((s,cuts))
D=Path('native/reading')
groups=collections.defaultdict(list)
for a in g.values():
 s='';cuts=[]
 for x in sorted(a,key=lambda x:x['start_offset']):
  b,e=x['start_offset'],x['end_offset'];v=x['text']
  if len(s)<b or len(v)!=e-b or s[b:e]!=v[:len(s[b:e])]:break
  if len(s)<e:s+=v[len(s)-b:];cuts.append(e)
 m=re.match(r'^\s*[#* ]*第\s*([0-9零一二三四五六七八九十百]+)\s*课',s)
 if m:
  i=int(m[1]) if m[1].isdigit() else num.get(m[1],0)
  if i and not rec.get(i):rec[i].append((s,cuts+['后有断口']))
 m=re.search(r'第\s*(\d+)\s*[–—至-]\s*(\d+)\s*课',s[:62])
 if m and 249<=int(m[1])<int(m[2])<=1078 and int(m[2])-int(m[1])<100:
  for i in range(int(m[1]),int(m[2])+1):groups[i].append((int(m[1]),int(m[2]),s,cuts))
import hashlib
notes="""从整套 Transformer 课表落到一个可训练的函数 y=wx+b。教学起点是区分权重、偏置与更新；这里只询问基础，没有训练结果。
从参数怎样更新追到谁决定训练目标。苹果落地的例子区分记忆、归纳、因果和规划，不能据此断言已经学会因果。
把知识的位置拆成长期参数与当前隐藏状态。由此可以做清空状态和冻结权重两种不同的干预。
把读取写成查询、匹配与加权汇总。相似度解释了信息怎样流动，尚未解释关系是否真实。
把一次读取延伸为多步计算，提出内部状态与语言输出可以分离。要验证增加内部步数是否真的改善推理。
将训练信号扩展到状态、预测和验证，提出表征坍塌风险。应同时检查不同输入是否被映成同一个状态。
把研究对象从固定网络移到认知单元和学习规则。候选假设必须能被反例推翻。
给假设加入主动反例和行动选择。需与同预算随机观察比较。
把知识当作可组织、修订和复用的关系，提出统一表示问题。还缺跨任务复用证据。
把短期状态更新与长期学习分开。提出用新情境测试学习成效。
提出最小认知单元，把稳定性和变化速度放在一起考察。统一方程仍需消融。
考察局部规则能否产生内部思考和自我监控。复杂行为本身不能证明涌现。
把可塑性、稳定性、判断等要求列为公理候选。公理间是否独立仍需证明。
把认知更新与行动放入同一个动态过程，明确状态与学习规则可分层变化。
把主动取证和知识巩固并入学习目标，提出在相同观测预算下比较新旧能力。
追问连续状态更新怎样形成离散结构。要用未见组合检验结构变化。
提出最小系统 MWS-0，开始把抽象要求缩小到可测试对象。
将概念形成单列为问题。可用外观改变而关系不变的样本检查概念是否稳定。
把理解与记住样例区分。可用改变机制后的反事实预测检验。
从识别关系转向连续推演。应分开测单步和多步错误。
把保存与读取单列。需要分别检查写入时丢失和读取时选错。
把记忆放到任务序列中，检验新学习是否损伤旧能力。
把更新规则自身作为学习对象。检验应保留未见任务族。
提出统一机制的可行性问题。共享参数还需要跨任务受益的证据。
讨论训练环境与目标，需控制不同方法得到的反馈量。
将候选机制缩到单个计算单元，明确后续要做局部替换检验。
转向单元之间如何协作。网络增益须与增加参数的增益区分。
尝试提炼智慧形成的共同条件。需要构造违反条件的对照。
寻找矩阵乘法和注意力之外的基础运算。应比较相同资源下的误差。
把局部计算、记忆和学习放到完整设计中，系统设计仍需训练检验。
追问信用分配能否用其他更新方式实现，需保留反向传播基线。
追问没有显式损失时何种反馈驱动进步。没有写出损失并不等于没有目标。
转向自主发现。中间原文缺失，不能从两端推断推导成立。""".splitlines()
def save(name,s):
 assert not re.search(r'libfile_|chatgpt.com/|file_0000|ghp_|PRIVATE KEY',s)
 (D/name).write_text(s)
def block(s,c):
 s=re.sub(r"https?://chatgpt.com/[^ )\n]+|libfile_[\w-]+|file_0000[\w-]+","[私有引用已移除]",s)
 return '片段终点 '+str(c)+' · SHA256 '+hashlib.sha256(s.encode()).hexdigest()+'\n\n~~~~~~~~text\n'+s+'\n~~~~~~~~\n\n'
links=collections.defaultdict(list)
for i,v in groups.items():
 for j,(a,b,s,c) in enumerate(v):
  name=f'joint{a}-{b}-{hashlib.sha256(s.encode()).hexdigest()[:6]}.md'
  if i==a:save(name,block(s,c))
  links[i].append(f'[联合回答 {a}–{b}]({name})')
for i,v in rec.items():
 name=f'answer{i:04}.md'
 out=''
 for s,c in v:out+=block(s,c)
 if i==33:
  a=next(a for a in g.values() if any(x['text'].startswith('# 第三十三课') for x in a))
  t=next(x for x in a if x['start_offset']==9708)
  out+='**6941 到 9708 之间缺 2767 字符。以下为另存的尾段。**\n\n'+block(t['text'],[11452])
 save(name,out)
 links[i].insert(0,f'[回答文字]({name})')
def summary(i,p):
 if i<=33:return notes[i-1]
 if i in rec:
  s=rec[i][-1][0]
  ls=[q.strip('#* ') for q in s.splitlines()[1:] if len(q)>13 and re.match('[一-龥*]',q) and 'sandbox:' not in q]
  return '回答摘句 · '+next((q for q in ls if re.search('结果|表明|发现|失败|说明|证明|并没有|推翻|没有|有效|提升|无法',q)),ls[0] if ls else s.splitlines()[0])[:150]
 if i>930:return p.split('未恢复。')[-1].split('###')[0].strip().splitlines()[0]
 if '候选' in p[:90]:prefix='候选 · '
 else:prefix='课页摘录 · '
 for q in p.splitlines()[1:]:
  if len(q)>5 and not q.startswith(('证据状态','状态','原始','尚未','本课所属','所属联合','未取得','恢复原文','按文件','参见','详见','#','本轮联合')):return prefix+q[:160]
 if links[i]:return '仅定位到联合回答。尚不能分离本课的独立贡献。'
 return '未定位到可归属的独立文字。请核对课页和实验交付，暂不推断本课结论。'
for start in range(1,1079,50):
 out=''
 for i in range(start,min(1079,start+50)):
  p=(root/f'lessons/{i:04}.md').read_text()
  title=rec[i][-1][0].splitlines()[0].strip('# ') if i in rec else p.splitlines()[0].strip('# ')
  if i==1:title='第一课：神经网络的学习原理'
  if i in [144,145]:links[i].append('[共同回答](../../native-cognition-1078/144-145.md)')
  if 947<=i<=979:links[i].append('[同号手动实验](../../native-cognition/tracks.md)')
  if i==122:links[i].append('[补跑审计](../../native-cognition/coverage122.txt)')
  out+=f'## {title}\n\n'+summary(i,p)+'\n\n'+f'[课页 {i}](../../native-cognition-1078/lessons/{i:04}.md) · '+' '.join(links[i])+'\n\n'
 save(f'volume{start:04}.md',out)
print(len(rec),sum(map(len,rec.values())),len(groups),sum(len(c)>1 for l in rec.values() for s,c in l))
extra={106:'固定策略与切换、复查频率',108:'零初始化与训练后分项表现',110:'推理轮数与参数预算',112:'证据采样配置对比',114:'随机观测预算对比',116:'规则族、噪声和精确恢复',118:'相关任务与观测噪声',120:'65参数、1500次更新的训练前后对照',124:'符号主动取证，无神经训练',129:'从误差学习请求扩展结构',135:'流式回放，评估样本不参与选择',140:'用小网络模仿贝叶斯复查策略',148:'在线关联与组合',149:'固定写入顺序比较1、2、4、8步',150:'在线原型与转移计数',151:'同一数据流比较六种策略',194:'字节程序归纳与宏迁移',207:'多数、最近值与联合键比较',217:'扣除已知基线后记忆残差，已给阶段边界',224:'反馈前一次性带噪键值读取',227:'同时统计准确率、Brier分数和高置信错误',230:'六个候选父变量与一个结果',231:'已知行动日志下学习表征',235:'冻结第233课模型测试'}
for i in range(253,261):extra[i]='253–260共用真值表实验，分别测未查询准确率、整表精确恢复与候选成本。未分课'
for i,n in extra.items():
 f=D/f'volume{1+(i-1)//50*50:04}.md'
 s=f.read_text();k=s.index('未定位到可归属',s.index(f'## 第{i}课'))
 save(f.name,s[:k]+'据源码与结果 · '+n+'。原答缺失。见[散件包](../archive/individual.zip)。'+s[s.index('\n',k):])
