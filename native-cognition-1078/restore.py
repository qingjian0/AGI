"""Run from archive directory. Rebuild original files without running their code."""
from pathlib import Path
import json,hashlib,zipfile,tempfile
rows=json.loads(Path('manifest.json').read_text())
for series in sorted(set(r[4] for r in rows)):
 with tempfile.TemporaryFile() as f:
  for p in sorted(Path('parts').glob(series+'.*')):f.write(p.read_bytes())
  with zipfile.ZipFile(f) as z:
   for i,name,size,digest,s in rows:
    if s!=series:continue
    assert Path(name).name==name and name not in ('.','..')
    b=z.read(str(i)+'/'+name)
    if len(b)!=size or hashlib.sha256(b).hexdigest()!=digest:raise ValueError(name)
    p=Path('restored')/str(i)/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_bytes()!=b:raise FileExistsError(p)
    p.write_bytes(b)
print(len(rows),'verified')
