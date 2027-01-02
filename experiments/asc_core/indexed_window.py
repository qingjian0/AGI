"""Build shared lexical feature sets once per context."""
import json
import keyword
from pathlib import Path
import re
import sys
import adaptive_window as aw

WORD = rb'(?<!\w)([A-Za-z_]\w*)(?!\w)'


def candidates(l,r):
    local = set(aw.h.IDENT.findall(l[-192:]+b'\0'+r[:63]))
    positions = {}
    for m in aw.h.IDENT.finditer(l+b'\0'+r):
        if not keyword.iskeyword(m[0].decode()):
            positions.setdefault(m[0],[]).append(m.start())
    assign = set(re.findall(WORD+rb'\s*=(?!=)',l.split(b'\n    return ')[0]))
    calls = set(re.findall(WORD+rb'\s*\(',l))
    attrs = set(re.findall(rb'\.'+WORD,l))
    expr = set(re.findall(WORD,l.rsplit(b'return ',1)[-1]+b' '+r))
    first = set(re.findall(WORD,l.split(b'\n')[0]))
    loops = set(re.findall(rb'(?=\bfor\s+'+WORD+rb')',l))
    x = []
    for name,loc in positions.items():
        d = min(abs(len(l)-i) for i in loc)
        x.append([name in local,min(d/256,1),1/(1+d),min(len(loc),10)/10,
                  name==b'self',name.isupper(),name.startswith(b'_'),len(name)/16,
                  name in assign,name in calls,name in attrs,name in expr,
                  name in first,name in loops,
                  any(l[max(0,i-2):i]==l[-2:] for i in loc if i<len(l))])
    return list(positions),x


if __name__=='__main__':
    aw.torch.set_num_threads(1)
    original = aw.h.candidates
    try:
        aw.h.candidates = candidates
        data = aw.run()
    finally:
        aw.h.candidates = original
    assert data['metrics']==json.loads(Path('adaptive-window.json').read_text())['metrics']
    if '--replay' in sys.argv:
        print('replay passed')
    else:
        print(json.dumps(data['seconds'],indent=2))
