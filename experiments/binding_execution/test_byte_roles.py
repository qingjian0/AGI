"""Independent mixed-layout and missing-key checks."""
import random

from .byte_roles import infer, learn, signed_cell, train


def test_mixed():
    rng=random.Random(81283)
    decoder=learn(7129,3)
    model=train(7129)[0][0]
    table=signed_cell()
    def gap():
        return bytes(rng.choices(b' \t',k=rng.randrange(17)))
    for i in range(512):
        names=[b'q',b'qq',b'qqq',b'z',b't',b's']
        writes=names+rng.choices(names,k=rng.randrange(1,60))
        vals={}
        parts=[]
        for k in writes:
            vals[k]=rng.randint(10,99)
            parts.append(k+gap()+b'='+gap()+str(vals[k]).encode()+b'\n')
        x,y=rng.sample(names,2)
        tail=gap()+b'*'+gap()+x+gap()+b'+' if i%2 else gap()+b'-'
        p=b''.join(parts)+x+tail+gap()+y+b' => '
        expected=vals[x]**2+vals[y] if i%2 else vals[x]-vals[y]
        assert infer(p,decoder,model,table)==f'{expected}\n'.encode()
        absent=b''.join(parts)+x+b'-r => '
        assert infer(absent,decoder,model,table)==b''


if __name__=='__main__':
    test_mixed()
