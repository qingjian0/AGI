"""Run from native-cognition with Python 3. No training or external data."""
import csv, io, json, zipfile, statistics, itertools
from pathlib import Path
def get(p,f):
 with zipfile.ZipFile(Path('packages')/p) as z:
  return z.read(f).decode()
a=json.loads(Path('aggregate1078.json').read_text())
print('多样续训减对照，单位百分点。末列为按训练种子整体翻转符号的双侧精确概率（假设零效应下符号可交换）')
for k,v in a['paired_varied_vs_control'].items():
 d=v['seed_diff']
 assert abs(statistics.mean(d)-v['difference'])<1e-8
 loo=[statistics.mean(x for j,x in enumerate(d) if j!=i) for i in range(3)]
 p=sum(abs(sum(x*s for x,s in zip(d,t)))>=abs(sum(d)) for t in itertools.product([-1,1],repeat=3))/8
 print(k,'均值 %.3f 留一范围 [%.3f,%.3f] p=%.2f'%(100*statistics.mean(d),100*min(loo),100*max(loo),p))
r=list(csv.DictReader(io.StringIO(get('NC979.zip','NC979/strict.csv'))))
assert len(set((x['seed'],x['task'],x['noise']) for x in r))==len(r)==1900
print('记忆门控。噪声 任务 采用数/190 采用后改善数 采用条件下平均收益 全组平均收益 去掉最大绝对影响一行后全组收益')
for key,g in itertools.groupby(sorted(r,key=lambda x:(x['noise'],x['task'])),lambda x:(x['noise'],x['task'])):
 g=list(g)
 assert len(g)==190 and all(float(x['gated'])==float(x['warm' if int(x['use']) else 'fresh']) for x in g)
 d=[float(x['fresh'])-float(x['gated']) for x in g if int(x['use'])]
 print(*key,len(d),sum(x>0 for x in d),*(round(x,6) for x in (sum(d)/max(1,len(d)),sum(d)/190,(sum(d)-max(d,key=abs,default=0))/189)))
