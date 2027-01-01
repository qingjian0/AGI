import numpy as np

def solve(X,y):
    A=np.column_stack((X,y)).copy(); n,d=X.shape; r=0; piv=[]
    for j in range(d):
        p=np.flatnonzero(A[r:,j])
        if not len(p): continue
        k=r+p[0]; A[[r,k]]=A[[k,r]]
        mask=A[:,j].astype(bool); mask[r]=False; A[mask]^=A[r]; piv.append(j); r+=1
        if r==n: break
    a=np.zeros(d,dtype=np.uint8); a[piv]=A[:r,-1]
    return a,r

def run():
    rng=np.random.default_rng(331)
    print('d,n,exact_recovery,mean_test_accuracy,full_rank_rate')
    for d in (8,16,32):
        for n in (d//2,d,d+4,d+8):
            exact=[]; acc=[]; ranks=[]
            for _ in range(200):
                a=rng.integers(0,2,d,dtype=np.uint8); X=rng.integers(0,2,(n,d),dtype=np.uint8); y=X@a%2
                b,r=solve(X,y); assert np.all(X@b%2==y)
                Z=rng.integers(0,2,(256,d),dtype=np.uint8)
                exact.append(np.array_equal(a,b)); acc.append(np.mean(Z@a%2==Z@b%2)); ranks.append(r==d)
            print(d,n,round(np.mean(exact),4),round(np.mean(acc),4),round(np.mean(ranks),4),sep=',')
if __name__=='__main__': run()
