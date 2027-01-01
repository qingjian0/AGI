from pathlib import Path
import zipfile,hashlib,csv
base=Path(__file__).resolve().parents[2]/'archive'
out=Path(__file__).with_name('archives.csv')
with out.open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['archive','sha256','verified_members','missing_members'])
 for p in sorted(base.glob('native_cognition_*review_public.zip')):
  if int(p.name.split('_')[2])<1099:continue
  prefix=p.name.split('_review')[0]
  paths=[p,*sorted(base.glob(prefix+'_weights*.zip'))]
  members={}
  for q in paths:
   with zipfile.ZipFile(q) as z:
    assert z.testzip() is None
    for n in z.namelist():members[n]=z.read(n)
  with zipfile.ZipFile(p) as z:
   lines=z.read('SHA256SUMS').decode().splitlines()
  ok=missing=0
  for line in lines:
   h,n=line.split('  ',1)
   if n not in members:missing+=1;continue
   assert hashlib.sha256(members[n]).hexdigest()==h,(p,n)
   ok+=1
  w.writerow([p.name,hashlib.sha256(p.read_bytes()).hexdigest(),ok,missing])
