import pytest

torch = pytest.importorskip("torch")

from agi_ai.learned_product import DigitProduct, HardFrozenAddition, product_digits
from agi_ai.native_multioperation import SharedDecimalCell


def test_local_product_loss_has_gradient():
    m = DigitProduct()
    loss = m.objective(torch.tensor([[3,4],[0,8]]),torch.tensor([[2,1],[0,0]]))
    loss.backward()
    assert m.table.grad is not None and torch.isfinite(m.table.grad).all()


def test_product_shift_tree_unequal_width_and_zero():
    # Unit test uses an intentionally given local arithmetic table. This
    # checks alignment mechanics, not the trained results.
    m = SharedDecimalCell(anchored=True)
    with torch.no_grad():
        m.kernel.fill_(-9)
        for a in range(10):
            for b in range(10):
                for c in range(2):
                    z=a+b+c
                    m.kernel[a,b,c,(z%10)*2+z//10]=9
    table=torch.tensor([[[(a*b)%10,(a*b)//10] for b in range(10)] for a in range(10)])
    a=torch.tensor([[9,9,1],[0,0,0],[2,3,1]])
    b=torch.tensor([[9,9],[4,3],[0,1]])
    result=product_digits(a,b,table,HardFrozenAddition(m))
    assert result.tolist()==[[1,0,7,9,1],[0]*5,[0,2,3,1,0]]


def test_invalid_digits_rejected():
    with pytest.raises(ValueError):
        product_digits(torch.tensor([[10]]),torch.tensor([[1]]),torch.zeros((10,10,2),dtype=torch.long),None)
