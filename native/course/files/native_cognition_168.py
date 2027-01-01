"""Counterfactuals in two explicit binary structural models."""
import numpy as np,json
def potential(u,model):
    y0=u<.3
    y1=u<.7 if model=='nested' else u>.3
    return y0,y1
def run(seed):
    r=np.random.default_rng(seed);out={}
    for model in ['nested','opposed']:
        u=r.random(100000)
        y0,y1=potential(u,model)
        a=r.integers(0,2,len(u)).astype(bool)
        y=np.where(a,y1,y0)
        # For an observed untreated individual with outcome 0, infer U
        # by rejection under the chosen structural model.
        prior=r.random(200000)
        p0,p1=potential(prior,model)
        posterior=p1[~p0].mean()
        out[model]=[y[~a].mean(),y[a].mean(),y0.mean(),y1.mean(),
                    y1[~y0].mean(),posterior,(y0&~y1).mean()]
    return out
if __name__=='__main__':
    raw=[run(s) for s in range(5)]
    mean={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
    print(json.dumps(mean,indent=2))
    with open('native_cognition_168_results.json','w') as f:
        json.dump(dict(columns=['observed_y_given_a0','observed_y_given_a1','do_a0','do_a1',
                                'individual_cf_empirical','individual_cf_model','harmed_fraction'],
                       seeds=list(range(5)),mean=mean,raw=raw),f,indent=2)
