from experiments.binding_execution.run import decimal, signed_cell


def test_decimal():
    table = signed_cell()
    for a in range(100):
        for b in range(100):
            assert decimal(a, b, 0, table) == a + b
            if a >= b:
                assert decimal(a, b, 1, table) == a - b


if __name__ == "__main__":
    test_decimal()
