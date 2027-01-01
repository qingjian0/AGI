"""第53课。Python 3 + NumPy。只用训练点选择公式。"""
import numpy as np
x = np.linspace(-2,2,32)
t = np.linspace(3,5,64)
tol = 1e-8
def mse(a,b):
    return np.mean((a-b)**2)

def fixed(y):
    def bases(z):
        return [np.vander(z,k,increasing=True) for k in range(1,5)] + [
            np.column_stack([np.ones_like(z),np.sin(z)])]
    fits = []
    for i,B in enumerate(bases(x)):
        w = np.linalg.lstsq(B,y,rcond=None)[0]
        e = mse(B@w,y)
        fits.append((32*np.log(max(e,1e-10))+len(w)*np.log(32),i,e,w))
    _,i,e,w = min(fits)
    if e <= tol:
        return ['常数','一次','二次','三次','正弦'][i],bases(t)[i]@w

# 以运算次数分层。每个节点保存表达式、训练值和可在新输入上执行的函数。
levels = [[] for _ in range(5)]
seen = set()
def add(k,s,f):
    v = f(x)
    key = tuple(v.round(11))
    if key not in seen:
        seen.add(key)
        levels[k].append((s,v,f))
add(0,'x',lambda z:z)
add(0,'1',np.ones_like)
for k in range(1,len(levels)):
    for s,_,f in levels[k-1]:
        add(k,f'sin({s})',lambda z,f=f:np.sin(f(z)))
    for j in range(k):
        for s,_,f in levels[j]:
            for u,_,g in levels[k-1-j]:
                for sign,op in zip('+-*',[np.add,np.subtract,np.multiply]):
                    add(k,f'({s}{sign}{u})',lambda z,f=f,g=g,op=op:op(f(z),g(z)))

def search(y):
    for level in levels:
        fits = []
        for s,v,f in level:
            d = v-v.mean()
            a = d@(y-y.mean())/(d@d) if d@d>1e-20 else 0.
            b = y.mean()-a*v.mean()
            fits.append((mse(a*v+b,y),s,a,b,f))
        e,s,a,b,f = min(fits)
        if e <= tol:
            return f'{a:.6g}*{s}{b:+.6g}',a*f(t)+b

print('各层候选数',list(map(len,levels)))
rng = np.random.default_rng(53)
cases = [('x sin(x)',lambda z:z*np.sin(z)),('sin(x²)',lambda z:np.sin(z*z)),
         ('(x+1)²',lambda z:(z+1)**2),('sin(x)+x²',lambda z:np.sin(z)+z*z),
         ('x⁴',lambda z:z**4),('exp(x)',np.exp),('随机',lambda z:rng.normal(size=z.size)),
         ('区间外变规则',lambda z:z*z+np.maximum(z-2,0)**2)]
for name,fn in cases:
    y = fn(x)
    predictions = [fixed(y),search(y)]
    truth = fn(t)
    print(name)
    for method,result in zip(['固定','组合'],predictions):
        if result is None:
            print(method,'拒答')
        else:
            form,p = result
            e = mse(p,truth)
            print(method,form,'外推MSE',format(e,'.4g'),'通过' if e<=tol else '失败')
