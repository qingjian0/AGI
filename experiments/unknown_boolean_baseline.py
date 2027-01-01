"""Exhaustive binary relation discovery; CPU-only reproducible baseline."""
import itertools
import random


def run():
    domain = list(itertools.product(range(2), repeat=8))
    pairs = list(itertools.combinations(range(8), 2))
    valid_tables = [
        table
        for table in range(16)
        if any((table >> i & 1) != (table >> (i ^ 1) & 1) for i in range(4))
        and any((table >> i & 1) != (table >> (i ^ 2) & 1) for i in range(4))
    ]
    for n in (4, 8, 16, 32, 64):
        unique = correct = 0
        for seed in range(100):
            rng = random.Random(seed)
            a, b = rng.choice(pairs)
            table = rng.choice(valid_tables)

            def y(x, table=table, a=a, b=b):
                return table >> (2 * x[a] + x[b]) & 1

            train = rng.sample(domain, n)
            labels = [y(x) for x in train]
            candidates = [
                (i, j, t)
                for i, j in pairs
                for t in range(16)
                if all((t >> (2 * x[i] + x[j]) & 1) == value
                       for x, value in zip(train, labels, strict=True))
            ]
            unique += len(candidates) == 1
            i, j, candidate_table = candidates[0]
            correct += all(
                (candidate_table >> (2 * x[i] + x[j]) & 1) == y(x)
                for x in domain
            )
        print(n, unique, correct)


if __name__ == "__main__":
    run()
