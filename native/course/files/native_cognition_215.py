"""NumPy CPU. Paired measurements, separate calibration. No adaptive sampling."""
import numpy as np,json
rules=[(0,0)]+[(t,b) for t in range(1,7) for b in (1,2,3)]
x=np.arange(1,11,.5)
F=np.array([x+2+b*np.maximum(x-t,0) for t,b in rules])
def run(seed,kind,n):
    rng=np.random.default_rng(seed)
    ids=np.arange(n)%19
    truth=F[ids].copy()
    if kind=='late':truth+=2*np.maximum(x-8,0)
    if kind=='wave':truth+=1.25*np.sin(2*x)
    if kind=='small':truth+=.35*np.sin(2*x)
    noise=2 if kind=='noisy' else 1
    y=truth[:,None,:]+noise*rng.normal(size=(n,3,len(x)))
    # First pass: posterior assuming unit Gaussian noise.
    err=((y[:,0,None,:]-F)**2).sum(2)
    best=err.argmin(1)
    conf=1/np.exp(-.5*(err-err.min(1)[:,None])).sum(1)
    rmse=np.sqrt(((truth-F[best])**2).mean(1))
    # Two new measurements at each location. Fit all 19 on their average.
    avg=(y[:,1]+y[:,2])/2
    score=2*((avg[:,None,:]-F)**2).mean(2).min(1)
    var=((y[:,1]-y[:,2])**2).mean(1)/2
    new=1/np.exp(-.5*(err-err.min(1)[:,None])/var[:,None]).sum(1)
    return np.c_[conf,rmse,score,score/var,new]
def main():
    cut=np.quantile(run(2150,'known',9500)[:,2:4],.95,axis=0)
    out=dict(cut=cut.tolist(),columns=['confidence','clean_rmse','raw','normalized','adjusted_confidence'],results={})
    for i,name in enumerate(['known','noisy','late','wave','small']):
        a=run(2151+i,name,3800)
        alarm=a[:,2:4]>cut
        high=a[:,0]>=.99
        bad=high&(a[:,1]>.5)
        stats=[high.mean(),bad.mean(),*alarm.mean(0),int(bad.sum()),int(alarm[bad,1].sum()),int(((a[:,4]>=.99)&(a[:,1]>.5)).sum()),int((a[:,4]>=.99).sum())]
        print(name,stats)
        out['results'][name]=dict(stats=stats,rows=a.tolist())
    out['stats_names']=['conf_ge_99pct','high_and_rmse_gt_0.5','raw_alarm','normalized_alarm','high_bad_count','normalized_hits_high_bad','adjusted_high_bad_count','adjusted_high_count']
    json.dump(out,open('native_cognition_215_results.json','w'))
if __name__=='__main__':main()
