"""Regression for explicit raw grammar, coordinate execution and shared-reader adapter."""
import pytest

np = pytest.importorskip("numpy")

from agi_ai.numeric_cognition import Mapping
from agi_ai.raw_numeric import (
    DIGIT,
    EQUAL,
    MINUS,
    NAME,
    PLUS,
    SEMICOLON,
    SPACE,
    RawNumeric,
    bind,
    shared_reader,
)


# Construct known-role weights as a software unit fixture, not a trained-model result.
@pytest.fixture
def model():
    m = RawNumeric()
    m.lex.fill(-20)
    m.role.fill(0)
    classes = {
        NAME: b"abcdefghijklmnopqrstuvwxyz",
        DIGIT: b"0123456789",
        SPACE: b" \t\n",
        EQUAL: b"=",
        SEMICOLON: b";",
        PLUS: b"+",
        MINUS: b"-",
    }
    for k, symbols in classes.items():
        for byte in symbols:
            m.lex[byte, k] = 20
            m.seen[byte] = True
    # Span role logits: current kind and next kind. Write name before '=', read otherwise.
    m.role[8 + NAME, 1] = 12
    m.role[16 + EQUAL, 0] = 24
    m.role[8 + DIGIT, 2] = 16
    for k in (EQUAL, SEMICOLON, PLUS, MINUS):
        m.role[8 + k, 3] = 32
    return m


def test_raw_variable_length_and_sign(model):
    mapping = Mapping(b"0123456789", tuple(range(10)))
    assert model.execute(b"alpha=0012; beta = 995; alpha+beta", mapping) == b"1007"
    assert model.execute(b"alpha=12;beta=995;alpha-beta", mapping) == b"-983"
    assert model.execute(b"alpha=12;alpha-alpha", mapping) == b"0"
    assert model.execute(b"a=1234;a=888;b=12;a+b", mapping) == b"900"


def test_nonstandard_digit_coordinates(model):
    mapping = Mapping(b"0123456789", (1, 0, 2, 3, 4, 5, 6, 7, 8, 9))
    assert model.execute(b"a=10; b=20; a+b", mapping) == b"22"


@pytest.mark.parametrize("raw", [
    b"AA=12;bb=34;AA+bb", b"aa=12;bb=34;aa*bb", b"aa=1 2;bb=34;aa+bb",
    b"aa=12;bb=34;a a+bb", b"aa=12;bb=34;cc+bb",
    b"aa==12;bb=34;aa+bb", b"aa=12;bb=34;(aa+bb)", b"",
])
def test_reject_invalid(model, raw):
    with pytest.raises(ValueError):
        model.execute(raw, Mapping(b"0123456789", tuple(range(10))))


def test_save_round_trip(model, tmp_path):
    path = tmp_path / "raw.npz"
    model.save(path)
    new = RawNumeric.load(path)
    assert np.array_equal(new.lex, model.lex)
    assert np.array_equal(new.role, model.role)
    assert np.array_equal(new.seen, model.seen)


def test_reader_cannot_select_nonmatching():
    with pytest.raises(ValueError):
        bind([(b"a", b"12"), (b"b", b"34")], b"a", lambda features: 1)


def test_shared_reader_adapter():
    torch = pytest.importorskip("torch")

    class LastMatch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, values, classes):
            assert classes == x.size(1) and values.shape == x.shape[:2] and x.size(2) == 5
            return x[..., 0] * 10 - x[..., 1]

    records = [(b"a", b"12"), (b"b", b"34"), (b"a", b"99")]
    assert bind(records, b"a", shared_reader(LastMatch())) == b"99"


def test_256_records_remain_a_binding_not_byte_generation():
    torch = pytest.importorskip("torch")
    from agi_ai.unified import HybridModel, UnifiedModel

    class NoByteHead(HybridModel):
        def components(self, features, values):
            raise AssertionError("binding selected byte head")

    model = NoByteHead()
    features = [[float(i == 255), 1 - i / 255, 0.0, 0.0, 1.0] for i in range(256)]
    tensor = torch.tensor([features], dtype=torch.float32)
    indices = torch.arange(256).unsqueeze(0)
    expected = int(UnifiedModel.forward(model, tensor, indices, 256).argmax(1).item())
    assert shared_reader(model)(features) == expected
