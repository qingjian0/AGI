"""Boundary checks for line-level memory. Only fixed internally generated arithmetic."""
import sys,json
import numpy as np
from .statement_roles import se,opcodes,score,augmentation,dataset


def trial(model,body):
    src='def check(flag):\n    a=1\n    b=2\n    '+body+'\n    return a+b\n'
    rec,x=se.features(src)
    from .statement_roles import context
    x=np.column_stack((x,context(src,rec)))
    w,b,v,c=model
    roles=(np.tanh(x@w+b)@v+c).argmax(1)
    ns={}
    exec(compile(src,'<fixed-check>','exec'),{'__builtins__':{}},ns)
    fn=ns['check']
    table=opcodes(fn.__code__)
    blocks=[]
    def hook(f,ev,arg):
        if f.f_code!=fn.__code__: return None
        if ev=='call':
            blocks.append([])
            f.f_trace_opcodes=True
        if ev=='line': blocks[-1].append(('line',f.f_lineno,None))
        if ev=='opcode' and (row:=table.get(f.f_lasti)) and row[0] in ('LOAD_FAST','STORE_FAST'):
            blocks[-1].append(row)
        return hook
    prev=sys.gettrace()
    try:
        sys.settrace(hook)
        fn(False)
        blocks.clear()
        sys.settrace(None)
        sys.settrace(hook)
        for flag in (True,False): fn(flag)
    finally:
        sys.settrace(prev)
    assert all(blocks) and len(blocks)==2, blocks
    result=score(blocks,rec,roles)[0]
    labels=se.labels(src)[0]
    result['oracle_roles']=score(blocks,rec,[labels.get(r[0],0) for r in rec])[0]
    return result


if __name__=='__main__':
    se.DATA={k:dataset(k) for k in se.TRAIN}
    se.DATA['extra']=augmentation()
    se.TRAIN=se.TRAIN+['extra']
    model=se.train(9901)
    out={body:trial(model,body) for body in ['a=b+1','a=b=4','a,b=b,a','a=3; b=a+1','if flag: a=3','a=3 if flag else b']}
    print(out)
    assert out['a=3; b=a+1']['oracle_roles']['line']<out['a=3; b=a+1']['oracle_roles']['opcode']
    se.Path(__file__).with_suffix('.json').write_text(json.dumps(out))
