import pytest

torch = pytest.importorskip("torch")

from agi_ai.compact_retention import pack_replay, unpack_replay


def test_roundtrip_dtype_and_shape():
    records = [(torch.arange(256), torch.tensor([1., 0.])),
               (torch.tensor([[True, False]]),)]
    blob = pack_replay(records)
    actual = unpack_replay(blob)
    for a, b in zip(actual, records, strict=True):
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype and torch.equal(x, y)
    assert len(blob) < sum(x.numel()*x.element_size() for r in records for x in r)


def test_rejects_lossy_values():
    for tensor in (torch.tensor([-1]), torch.tensor([256]), torch.tensor([.5])):
        with pytest.raises(ValueError):
            pack_replay([(tensor,)])
