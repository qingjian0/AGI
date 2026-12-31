"""Recalculate paired performance, worst seed and leave-one-seed-out sensitivity."""
import json,statistics as st,itertools
from pathlib import Path
d=json.loads(Path('reports/1078.json').read_text())
print('|任务|对照双正确|多样训练双正确|差值百分点|最差种子差值|去掉任一种子后最低平均差值|')
print('|---|---:|---:|---:|---:|---:|')
for k,p in d['paired_varied_vs_control'].items():
 a,b=[d['cont_'][m]['cases'][k] for m in ['control','varied']]
 x=[b['seed_both'][t]-v for t,v in a['seed_both'].items()]
 assert len(x)==3 and abs(st.mean(x)-p['difference'])<1e-9
 assert abs((p['rescues']-p['harms'])/768-st.mean(x))<1e-9
 print(f"|{k}|{a['both']:.2%}|{b['both']:.2%}|{100*st.mean(x):+.2f}|{100*min(x):+.2f}|{100*min(map(st.mean,itertools.combinations(x,2))):+.2f}|")
