"""第55课。纯 Python 3，确定性穷举。仅学习 y=x²+1[x>h] 的阈值。"""
from statistics import mean

def y(x,h):
    return x*x + int(x>h)

def learn(observe,budget):
    # 第54课的整数候选，外加永不跳变。用全部整数点建立共同基线。
    old = [(x,observe(x)) for x in range(2,11)]
    candidates = [h for h in [*range(2,10),float('inf')]
                  if all(y(x,h)==v for x,v in old)]
    assert len(candidates)==1
    h = candidates[0]
    lo,hi = h,h+1
    trace = []
    for _ in range(budget):
        x = (lo+hi)/2
        v = observe(x)
        prediction = y(x,h)
        if v == x*x:
            lo = x
        elif v == x*x+1:
            hi = x
        else:
            raise ValueError('观测超出单位阶跃模型')
        # 保留所有符合证据的实数阈值 [lo,hi)，取下界作点预测。
        h = lo
        trace.append((x,prediction,v,lo,hi))
    assert all(y(x,h)==v for x,_,v,_,_ in trace)
    return h,trace,sum(y(x,h)!=v for x,v in old)

def evaluate(truth,budget):
    h,trace,forgot = learn(lambda x:y(x,truth),budget)
    # 每个单位区间256个独立测试点，均避开整数和最多四轮二分的探测点。
    base = int(truth)
    test = [base+(j+0.5)/256 for j in range(256)]
    assert not set(test).intersection(row[0] for row in trace)
    acc = mean(y(x,h)==y(x,truth) for x in test)
    return h==truth,acc,forgot

if __name__=='__main__':
    print('x, old prediction, observation, lower inclusive, upper exclusive')
    for row in learn(lambda x:y(x,2.5),4)[1]:
        print(row)
    for name,offsets in [('integer',[0]),('sixteenths',[i/16 for i in range(1,16)]),
                         ('off-grid',[(2*i+1)/32 for i in range(16)])]:
        truths = [k+d for k in range(2,10) for d in offsets]
        print(name,len(truths),'tasks; budget, exact count, local accuracy, integer errors')
        for budget in (0,1,2,3,4):
            exact,acc,forgot = zip(*(evaluate(t,budget) for t in truths))
            print(budget,sum(exact),f'{mean(acc):.6%}',sum(forgot))
            assert sum(forgot)==0
