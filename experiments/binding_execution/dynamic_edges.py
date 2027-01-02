"""Contrast static links with executed CPython local stores, seed 9901.
Only LOAD_FAST after a recorded STORE_FAST, no input arguments or closures.
The runtime-assisted mode receives executed name positions and frame identity.
"""
import dis,functools,json,sys
from collections import Counter
import numpy as np
from . import static_edges as se
from .runtime_data import workloads


@functools.lru_cache(None)
def opcodes(code):
    return {i.offset:(i.opname,i.argval,(i.positions.lineno,i.positions.col_offset))
            for i in dis.get_instructions(code,adaptive=False)}


def audit():
    se.DATA={k:se.dataset(k) for k in se.TRAIN}
    w,b,v,c=se.train(9901)
    predictions={}
    counts={}
    for name in ['difflib','pprint','ipaddress','ast','tokenize']:
        assert name not in se.TRAIN+se.TEST
        rec,x,y,frames,digest=se.dataset(name)
        roles=(np.tanh(x@w+b)@v+c).argmax(1)
        predictions[name]=(se.edges(rec,roles),se.edges(rec,y,frames),
                           {p:(key,role) for (p,key,*_),role in zip(rec,roles)})
        counts[name]=Counter()
    def attach(frame,event,arg):
        if event!='call' or frame.f_globals.get('__name__')!=name:
            return None
        frame.f_trace_lines=False
        frame.f_trace_opcodes=True
        table=opcodes(frame.f_code)
        last={}
        learned={}
        def trace(f,ev,arg):
            if ev=='exception':
                last.clear()
                learned.clear()
            if ev!='opcode': return trace
            op,key,pos=table.get(f.f_lasti,('',None,None))
            if op in ('DELETE_FAST','LOAD_FAST_AND_CLEAR'):
                last.pop(key,None)
                learned.pop(key,None)
                return trace
            if op not in ('LOAD_FAST','LOAD_FAST_CHECK','STORE_FAST'): return trace
            token,role=tags.get(pos,(None,0))
            if op!='STORE_FAST' and key in last:
                count['events']+=1
                count['static']+=int(static.get(pos)==last[key])
                count['ast_static']+=int(oracle.get(pos)==last[key])
                count['executed']+=int(role in (1,4) and learned.get(token)==last[key])
                count['missing_position']+=int(token!=key)
            if role==2: learned[token]=pos
            if op=='STORE_FAST': last[key]=pos
            return trace
        return trace
    previous=sys.gettrace()
    for split,module,call in workloads():
        name=module.__name__
        if name not in predictions: continue
        static,oracle,tags=predictions[name]
        count=counts[name]
        try:
            sys.settrace(attach)
            call()
        finally:
            sys.settrace(previous)
    return counts


if __name__=='__main__':
    results=audit()
    print(results,sum(results.values(),Counter()))
    se.Path(__file__).with_suffix('.json').write_text(json.dumps(results))
