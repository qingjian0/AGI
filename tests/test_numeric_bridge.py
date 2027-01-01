import importlib

import pytest

pytest.importorskip("numpy")
bridge = importlib.import_module("agi_ai.numeric_bridge")
numeric = importlib.import_module("agi_ai.numeric_cognition")
calibration = importlib.import_module("agi_ai.sequential_evidence").Calibration


def test_discovery_with_overlapping_names():
    truth = numeric.Mapping(b"ABCD", (3, 0, 1, 2))
    def observe(q):
        return numeric.Observation(q, *truth.predict(q))
    b = bridge.Bridge.discover(truth.symbols, observe, calibration(0, 0))
    assert b.discovery.mapping == truth
    assert b.discovery.observations <= 7
    # A=3 B=0 C=1 D=2; AD is 14, CC is 5.
    assert b.execute(b"A=AD; C=CC; A-C") == b"DC"
    assert b.execute(b"A=AD; C=CC; C-A") == b"-DC"
    assert b.execute(b"A=AD; C=CC; A+C") == b"CBA"


def test_invalid_or_uncalibrated():
    def unused(_):
        raise AssertionError("must not query")
    with pytest.raises(ValueError):
        bridge.Bridge.discover(b"A+", unused, calibration(0, 0))
    b = bridge.Bridge.discover(b"AB", unused, calibration(None, 0))
    with pytest.raises(ValueError):
        b.execute(b"A=A; B=B; A+B")


def test_unsafe_syntax_refused():
    mapping = numeric.Mapping(b"AB", (0, 1))
    b = bridge.Bridge.discover(b"AB", lambda q: numeric.Observation(q, *mapping.predict(q)),
                              calibration(0, 0))
    for raw in (b"A=A;B=B;A*B", b"A=A A;B=B;A+B", b"A=A;B=B;A+C"):
        with pytest.raises(ValueError):
            b.execute(raw)
