import numpy as np

def run(seed):
    rng=np.random.default_rng(seed)
    # A: unknown affine mechanism, two observations, zero initialization
    a,b=rng.uniform(-5,5,2)
    X=np.array([[1.,1.],[3.,1.]])
    y=X@np.array([a,b]); Q=np.column_stack([np.arange(10.,101.),np.ones(91)])
    w=np.zeros(2)
    for _ in range(2): w += np.linalg.solve(X.T@X+1e-8*np.eye(2),X.T@(y-X@w))
    gd=np.zeros(2)
    for _ in range(2): gd+=.05*X.T@(y-X@gd)
    target=Q@np.array([a,b])
    # B: protected versus ordinary normalized update
    old=np.array([1.,0.]); new=np.array([1.,1.]); w0=np.array([2.,0.]); e=5-new@w0
    P=np.eye(2)-np.outer(old,old); u=P@new
    wp=w0+e*u/(new@u); wn=w0+e*new/(new@new)
    # C: random normalized keys, online delta memory
    scores=[]
    for n in [1,4,16,32,64,128]:
        K=rng.normal(size=(n,32)); K/=np.linalg.norm(K,axis=1,keepdims=True)
        V=np.eye(128)[rng.choice(128,n,replace=False)]
        M=np.zeros((32,128))
        for k,v in zip(K,V): M+=np.outer(k,v-k@M)
        scores.append(np.mean(np.argmax(K@M,axis=1)==np.argmax(V,axis=1)))
    return [np.mean((Q@w-target)**2),np.mean((Q@gd-target)**2),abs(old@wp-2),abs(old@wn-2),abs(new@wp-5),*scores]
if __name__=='__main__':
    results=np.array([run(s) for s in range(20)])
    print('20 seeds mean:',results.mean(0))
    print('memory std:',results[:,5:].std(0))
