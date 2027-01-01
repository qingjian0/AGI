import numpy as np
from itertools import product
# Candidate grammar is fixed; coefficients fitted without true formula labels.
labels=['base']+[f'{f}{k}' for f,k in product(['sin','cos'],range(1,7))]+['cubic','exp']
def design(x,l):
    a=np.stack([np.ones_like(x),x,x*x],-1)
    if l=='base':return a
    z=x**3 if l=='cubic' else np.exp(x) if l=='exp' else getattr(np,l[:3])(int(l[3:])*x)
    return np.column_stack([a,z])
def run(seed,world):
    r=np.random.default_rng(seed); b=r.normal(size=3)
    def truth(x):
        y=design(x,'base')@b
        return y+({'base':lambda:0,'sin4':lambda:1.2*np.sin(4*x),'cubic':lambda:.8*x**3,'outside':lambda:1.2*np.sin(8*x)}[world]())
    x=r.uniform(-1,1,24); y=truth(x)+r.normal(0,.1,24)
    v=r.uniform(-1,1,24); vy=truth(v)+r.normal(0,.1,24)
    t=np.linspace(-2,2,401); ty=truth(t)
    fits=[np.linalg.lstsq(design(x,l),y,rcond=None)[0] for l in labels]
    err=np.array([np.mean((design(v,l)@w-vy)**2) for l,w in zip(labels,fits)])
    best=err.argmin(); chosen=best if err[best]+.005<err[0] else 0
    # independent audit, not used in selection
    q=r.uniform(-1,1,32); qy=truth(q)+r.normal(0,.1,32)
    audit=np.mean((design(q,labels[chosen])@fits[chosen]-qy)**2)>.035
    return [np.mean((design(t,labels[j])@fits[j]-ty)**2) for j in [0,best,chosen]]+[labels[chosen]==world,chosen!=0,audit]
if __name__=='__main__':
    print('300 seeds per world; 24 fit + 24 selection + 32 audit observations; 401 noiseless extrapolation points; 15 candidate structures')
    print('world | median MSE base, unrestricted selection, penalized selection | exact structure %, expansion %, audit rejection %')
    for world in ['base','sin4','cubic','outside']:
        a=np.array([run(s,world) for s in range(300)])
        print(world,np.round(np.median(a[:,:3],axis=0),5),np.round(a[:,3:].mean(0)*100,2))
