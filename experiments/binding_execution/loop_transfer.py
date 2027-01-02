"""No loop training. Fixed back-edge, learned test and write policy."""
from .commit_policy import ast,apply,parse,policy,oracle,train,examples,json,np,Path,ProcessPoolExecutor


def run(source,inputs,p,mode,cap):
    node=ast.parse(source).body[0]
    assert isinstance(node,ast.While) and not node.orelse
    writes=parse(ast.unparse(ast.Module(body=node.body,type_ignores=[])))
    block=(node.test,*writes[1:])
    env=inputs.copy()
    for i in range(cap+1):
        action=policy(block,env,p,mode)
        if action==0:
            return env,i
        if i==cap:
            break
        env=apply(block,env,action)
    return None,None


def worker(seed):
    data=examples(seed)
    results={}
    for mode in ('raw','scaled','relation'):
        p=train(data,seed,mode)
        for n in (0,1,8,32,128,512):
            counts=np.zeros(4,int)
            for start in (-130,0,219):
                for op in ('<','>','<=','>=','!='):
                    step=-1 if op in ('>','>=') else 1
                    limit=start+(n-int(op in ('<=','>=')))*step
                    for simultaneous in (False,True):
                        expr='i+1' if step==1 else 'i-1'
                        body='i,acc='+expr+',acc+i' if simultaneous else 'i='+expr+'; acc=acc+i'
                        src='while i'+op+'limit: '+body
                        inputs=dict(i=start,acc=7,limit=limit)
                        gold=oracle(src,inputs)
                        assert gold['i']==start+n*step
                        pred,t=run(src,inputs,p,mode,600)
                        counts+=[pred==gold,t==n,t is None,1]
            results[mode+'/'+str(n)]=counts.tolist()
    return results


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(worker,range(11001,11009)))
    totals={k:np.sum([r[k] for r in runs],0).tolist() for k in runs[0]}
    print(totals)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(fields=['state','iterations','timeout','total'],totals=totals,runs=runs)))
