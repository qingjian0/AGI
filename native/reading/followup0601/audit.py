from pathlib import Path
import numpy as np, csv,json,itertools
root=Path('../../../native-cognition/evidence')
with open('missing.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['batch','n','task','model'])
 for a,ns,ts,ms in [(601,[32,128,512],['quadratic','cubic'],['mlp','bilinear']),(631,[128,512],range(4),['mlp','recursive'])]:
  seen={tuple(s.split()[:3]) for s in (root/f'native_cognition_{a}_{a+29}_results.txt').read_text().splitlines()}
  for key in itertools.product(ns,ts,ms):
   if tuple(map(str,key)) not in seen:out.writerow([a,*key])
with open('means.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['batch','n','task','model','id','ood'])
 for a in [661,691]:
  data=json.loads((root/f'native_cognition_{a}_{a+29}_results.json').read_text())
  key=lambda r:(r.get('n',512),r['task'],r['model'])
  for k,g in itertools.groupby(sorted(data,key=key),key):
   rows=list(g)
   assert sorted(r['seed'] for r in rows)==[0,1,2]
   out.writerow([a,*k,*[np.mean([r[q] for r in rows]) for q in ['id','ood']]])
