"""Three binary causal models with identical observational distributions."""
import numpy as np,json
# X -> Y, Y -> X, latent U -> X,Y. All match P(X=Y)=.9.
# Common cause uses independent flips with (1-2e)^2=.8.
E=(1-np.sqrt(.8))/2
def sample(r,n,model,intervene=False):
    x=r.integers(0,2,n)
    if intervene:
        if model==0: y=x^(r.random(n)<.1)
        else: y=r.integers(0,2,n)
    elif model==0: y=x^(r.random(n)<.1)
    elif model==1:
        y=r.integers(0,2,n);x=y^(r.random(n)<.1)
    else:
        u=r.integers(0,2,n)
        x=u^(r.random(n)<E);y=u^(r.random(n)<E)
    return x.astype(int),y.astype(int)
def logprob(x,y,intervene):
    # Equal observational likelihoods by construction.
    if not intervene: return np.repeat(np.log(np.where(x==y,.45,.05))[:,None],3,1).sum(0)
    return np.array([np.log(np.where(x==y,.9,.1)).sum(),len(x)*np.log(.5),len(x)*np.log(.5)])
def run(seed):
    r=np.random.default_rng(seed);out={}
    for model in range(3):
        for n in (4,16,64):
            stats=[]
            for _ in range(1000):
                x,y=sample(r,64,model)
                ll=logprob(x,y,False)
                a,b=sample(r,n,model,True)
                ll+=logprob(a,b,True)
                post=np.exp(ll-ll.max());post/=post.sum()
                # Only test whether X causes Y. Reverse and confounder remain tied.
                causal=post[0]>.5
                stats.append([causal==(model==0),post[model],post[0],abs(post[1]-post[2])])
            out[f'{model}/{n}']=np.mean(stats,0).tolist()
    # Both intervention directions distinguish all three candidates.
    for model in range(3):
        n=32
        stats=[]
        for _ in range(2000):
            x,y=sample(r,n,model,True)
            a=r.integers(0,2,n)
            b=a^(r.random(n)<.1) if model==1 else r.integers(0,2,n)
            
            # Reverse intervention: X responds to Y only in model 1.
            ll2=np.array([n*np.log(.5),np.log(np.where(a==b,.9,.1)).sum(),n*np.log(.5)])
            ll=logprob(x,y,True)+ll2
            post=np.exp(ll-ll.max());post/=post.sum()
            stats.append([int(post.argmax()==model),post[model]])
        out[f'both/{model}']=np.mean(stats,0).tolist()
    return out
if __name__=='__main__':
    raw=[run(s) for s in range(5)]
    mean={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
    print(json.dumps(mean,indent=2))
    with open('native_cognition_167_results.json','w') as f:
        json.dump(dict(models=['X_to_Y','Y_to_X','hidden_common_cause'],
          columns=['forward_cause_classification','true_model_posterior','forward_posterior','reverse_confounder_gap'],both_columns=['three_model_accuracy','true_model_posterior'],mean=mean,raw=raw),f,indent=2)
