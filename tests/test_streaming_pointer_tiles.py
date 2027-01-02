"""Ragged grouped streaming pointer tiles preserve exact full prefix."""
import pytest

torch = pytest.importorskip("torch")

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.copy_stream import CopyState
from agi_ai.sequence_stream import SequenceState


@pytest.mark.parametrize("key_tile,recompute", [(None,False),(None,True),(2,False),(2,True)])
def test_stream_blocks_match_dense_gradient_and_history(key_tile,recompute):
    torch.manual_seed(511)
    model = CopySequence(7).double()
    ids = torch.randint(0,256,(4,8))
    mask = torch.tensor([[1,0,1,1,0,1,1,0],[0,0,0,0,0,0,0,0],
                         [1,1,0,1,1,1,0,0],[1,0,0,1,0,0,0,0]], dtype=torch.bool)
    ids[~mask] = -5
    keys = tuple(torch.randn(n,7,dtype=torch.float64,requires_grad=True)
                 for n in (0,5,15,6))
    tokens = tuple(torch.randint(0,256,(len(k),)) for k in keys)
    old = CopyState(SequenceState(torch.randn(1,4,7,dtype=torch.float64,requires_grad=True),
                                  torch.randn(4,7,7,dtype=torch.float64,requires_grad=True)),
                    keys,tokens)
    # Row 0 has 15 leading pad keys in common group with row 2.
    base,bs = model.advance(ids,old,mask,grouped=True)
    val,vs = model.advance(ids,old,mask,grouped=True,pointer_block_size=3,
                          recompute_pointer=recompute,key_tile_size=key_tile)
    for a,b in ((val,base),(vs.base.recurrent,bs.base.recurrent),
                (vs.base.context,bs.base.context),*zip(vs.keys,bs.keys,strict=True)):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    for a,b in zip(vs.ids,bs.ids,strict=True):
        assert torch.equal(a,b)
    variables = [*model.parameters(),old.base.recurrent,old.base.context,*keys]

    def objective(y,s):
        return (y[mask].square().mean()+s.base.context.square().mean()
                +s.base.recurrent.square().mean()+sum(k.square().sum() for k in s.keys))

    ga = torch.autograd.grad(objective(val,vs),variables,allow_unused=True)
    gb = torch.autograd.grad(objective(base,bs),variables,allow_unused=True)
    for a,b in zip(ga,gb,strict=True):
        if a is None or b is None:
            assert a is b is None
        else:
            torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)


def test_multichunk_history_matches_full_and_all_empty():
    torch.manual_seed(79)
    model = CopySequence(5).double()
    ids = torch.randint(0,256,(3,19))
    mask = torch.rand(3,19)>.25
    mask[:,5:8] = False
    ids[~mask] = -99
    ref = model(ids,mask,pointer_block_size=4,recompute_pointer=True)
    outputs, state = [], None
    for a,b in ((0,5),(5,8),(8,13),(13,19)):
        out,state = model.advance(ids[:,a:b],state,mask[:,a:b],grouped=True,
                                  pointer_block_size=3,recompute_pointer=True,key_tile_size=4)
        outputs.append(out)
    val = torch.cat(outputs,1)
    torch.testing.assert_close(val,ref,atol=1e-10,rtol=1e-10)
    for a,b in zip(torch.autograd.grad(val[mask].square().mean(),model.parameters()),
                   torch.autograd.grad(ref[mask].square().mean(),model.parameters()),strict=True):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)


def test_streaming_pointer_options_rejected():
    m = CopySequence(3)
    ids = torch.tensor([[4]])
    for kwargs in ({'pointer_block_size':2},{'grouped':True,'pointer_block_size':0},
                   {'grouped':True,'key_tile_size':1},
                   {'grouped':True,'pointer_block_size':1,'key_tile_size':False},
                   {'grouped':True,'recompute_pointer':True}):
        with pytest.raises(ValueError):
            m.advance(ids,**kwargs)


def test_tiled_stable_large_scores_and_padding():
    from agi_ai.tiled_pointer import grouped_blocked_mix

    torch.manual_seed(337)
    query = torch.randn(2,7,5,dtype=torch.float64)*100
    key = torch.randn(2,16,5,dtype=torch.float64)*100
    gate = torch.randn(2,7,1,dtype=torch.float64)
    gen = torch.randn(2,7,256,dtype=torch.float64)
    ids = torch.randint(0,256,(2,16))
    left = torch.tensor([9,0])
    kwargs = {"block_size":3,"recompute":False}
    dense = grouped_blocked_mix(query,key,gate,gen,ids,left,9,5,**kwargs)
    tiled = grouped_blocked_mix(query,key,gate,gen,ids,left,9,5,key_tile_size=2,**kwargs)
    assert torch.isfinite(tiled).all()
    torch.testing.assert_close(tiled,dense,atol=1e-10,rtol=1e-10)


def test_half_accumulation_long_prefix_does_not_overflow():
    from agi_ai.tiled_pointer import grouped_blocked_mix

    n = 65_600  # FP16 equal-score sum would overflow without FP32 accumulation.
    query = torch.zeros(1,1,1,dtype=torch.float16)
    key = torch.zeros(1,n,1,dtype=torch.float16)
    gate = torch.full((1,1,1),4,dtype=torch.float16)
    gen = torch.zeros(1,1,256,dtype=torch.float16)
    ids = torch.full((1,n),12,dtype=torch.long)
    out = grouped_blocked_mix(query,key,gate,gen,ids,torch.tensor([0]),n-1,1,
                             block_size=1,key_tile_size=8192)
    assert torch.isfinite(out).all()
    assert out.argmax(-1).item() == 12
    assert float(out[0,0,12].exp()) > .97
