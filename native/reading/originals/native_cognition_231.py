"""NumPy CPU. Observation-only representation fitting with known signed action logs.
Latent labels are used only by post-hoc probes and for evaluation."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def basis(r,n):return np.linalg.qr(r.normal(size=(128,n)))[0]
def run(seed):
    r=np.random.default_rng(23100+seed)
    M=r.normal(size=(4,128));M/=np.linalg.norm(M,axis=1,keepdims=True)
    N=basis(r,12).T
    new=basis(r,12).T
    idx=r.permutation(6)[:4];D=np.eye(6)[:,idx]
    def observe(z,n,N):return z@M+2.5*n@N+.09*r.normal(size=(len(z),128))
    def sample(n):
        z=r.normal(size=(n,4));b=r.normal(size=(n,12))
        a=np.eye(6)[r.integers(6,size=n)]*r.choice([-1,1],(n,1))
        x=observe(z,b,N);y=observe(.92*z+a@D,.8*b+.6*r.normal(size=b.shape),N)
        return x,y,a
    x,y,a=sample(3072)
    def effects(u):
        return np.linalg.lstsq(u,y-x,rcond=None)[0]
    B=effects(a)
    # Null threshold by permuting action labels, maximum over all six controls.
    null=[effects(r.permutation(a)) for _ in range(40)]
    cut=max(np.linalg.norm(b,axis=1).max() for b in null)
    mask=np.linalg.norm(B,axis=1)>cut
    E=B[mask].T
    # Least squares inverse sensor readout; regularization suppresses nuisance.
    inv=np.linalg.solve(x.T@x/len(x)+.1*np.eye(128),E)
    _,_,v=np.linalg.svd(x,full_matrices=False)
    enc={'random':basis(r,4),'PCA':v[:4].T,'shuffled':null[0][:4].T,'effect':E,'whitened':inv}
    z=r.normal(size=(512,4));xp=observe(z,r.normal(size=(512,12)),N)
    z0=r.normal(size=(512,4));n0=r.normal(size=(512,12));xt=observe(z0,n0,N)
    tests=[xt,observe(z0,3*n0,N),observe(z0,n0,new)]
    # New actions combine two distinct effective controls; never seen in training.
    actions=np.array([np.eye(6)[idx[r.random((512,4)).argsort(1)[:,:2]]]*r.choice([-1,1],(512,2,1)) for _ in range(12)]).sum(2)
    target=z0.copy()
    for u in actions:target=.92*target+u@D
    calib=observe(r.normal(size=(1024,4)),r.normal(size=(1024,12)),new)
    # Preserve responses along previously learned action directions.
    J=np.linalg.solve(calib.T@calib/len(calib)+.1*np.eye(128),E)
    adapted=J@np.linalg.pinv(E.T@J)@(E.T@inv)
    out=dict(identified=int(np.array_equal(mask,D.any(1))),dim=int(mask.sum()))
    for name,F in enc.items():
        # Fit transition before any probe sees ground truth.
        h=x@F
        W=np.linalg.lstsq(np.c_[h,a],y@F,rcond=None)[0]
        probe=np.linalg.lstsq(xp@F,z,rcond=None)[0]
        def R2(pred,t):return float(1-((pred-t)**2).sum()/((t-t.mean(0))**2).sum())
        scores=[R2(t@F@probe,z0) for t in tests]
        state=xt@F
        for u in actions:state=np.c_[state,u]@W
        scores.append(R2(state@probe,target))
        out[name]=scores
        if name=='whitened':
            out['adapted']=R2(tests[2]@adapted@probe,z0)
            out['actions_only']=R2((state-xt@F@np.linalg.matrix_power(W[:F.shape[1]],12))@probe,target)
            out['no_actions']=R2(xt@F@np.linalg.matrix_power(W[:F.shape[1]],12)@probe,target)
            if seed==0:np.savez_compressed('native_cognition_231_model.npz',encoder=F,transition=W,probe=probe,effects=E,adapted=adapted)

    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:raw=pool.map(run,range(40))
    mean={k:np.mean([a[k] for a in raw],0).tolist() for k in raw[0]}
    print(mean)
    json.dump(dict(columns=['same_R2','triple_nuisance_R2','new_nuisance_R2','12step_joint_R2'],mean=mean,raw=raw),open('native_cognition_231_results.json','w'),indent=2)
