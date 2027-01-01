import numpy as np

def run(n,d,seed):
    rng=np.random.default_rng(seed)
    K=rng.normal(size=(n,d)); K/=np.linalg.norm(K,axis=1,keepdims=True)
    V=rng.choice([-1.,1.],size=(n,32))
    M=np.zeros((d,32))
    for k,v in zip(K,V): M+=np.outer(k,v-k@M)
    P=np.linalg.pinv(K)@V
    R=np.linalg.solve(K.T@K+0.01*np.eye(d),K.T@V)
    return [np.mean((K@w-V)**2) for w in (M,P,R)]

if __name__=='__main__':
    print('N d delta_MSE pinv_MSE ridge_MSE')
    for n in (8,16,32,64,128,256):
        for d in (32,128):
            a=np.array([run(n,d,s) for s in range(10)])
            print(n,d,*[f'{x:.8g}' for x in a.mean(0)])
