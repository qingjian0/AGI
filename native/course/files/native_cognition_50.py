import numpy as np

def experiment(n, d, seed):
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(n,d)); K /= np.linalg.norm(K,axis=1,keepdims=True)
    V = rng.choice([-1.,1.],size=(n,32))
    M = np.zeros((d,32)); Q = np.empty((d,0)); rejected=0
    for k,v in zip(K,V):
        u = k-Q@(Q.T@k)
        u -= Q@(Q.T@u)
        if np.linalg.norm(u)<1e-9:
            rejected+=1; continue
        M += np.outer(u,v-k@M)/(k@u)
        Q = np.column_stack((Q,u/np.linalg.norm(u)))
    return np.mean((K@M-V)**2),np.max(np.abs(K[:n-rejected]@M-V[:n-rejected])),rejected

if __name__=='__main__':
    print('facts dimension mean_MSE max_accepted_error rejected')
    for n in (8,16,32,64):
        a=np.array([experiment(n,32,s) for s in range(10)])
        print(n,32,a[:,0].mean(),a[:,1].max(),a[:,2].mean())
