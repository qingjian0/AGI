"""Compare a structured 93-query ANF design with random GF(2) designs."""
from __future__ import annotations

import itertools
import json
import random


DIMENSIONS = 8
MAX_DEGREE = 3
TERM_COUNT = sum(
    len(tuple(itertools.combinations(range(DIMENSIONS), degree)))
    for degree in range(MAX_DEGREE + 1)
)


def build_evaluation_rows() -> tuple[int, ...]:
    """Encode each truth-table evaluation row as a 93-bit integer."""
    terms = tuple(
        sum(1 << index for index in combination)
        for degree in range(MAX_DEGREE + 1)
        for combination in itertools.combinations(range(DIMENSIONS), degree)
    )
    return tuple(
        sum(
            1 << term_index
            for term_index, term in enumerate(terms)
            if input_mask & term == term
        )
        for input_mask in range(1 << DIMENSIONS)
    )


def gf2_rank(rows: tuple[int, ...], query_ids: list[int] | tuple[int, ...]) -> int:
    """Return row rank using integer-bitset Gaussian elimination over GF(2)."""
    basis: dict[int, int] = {}
    for query_id in query_ids:
        if not 0 <= query_id < len(rows):
            raise ValueError("query ID outside the truth-table domain")
        vector = rows[query_id]
        while vector:
            pivot = vector.bit_length() - 1
            if pivot in basis:
                vector ^= basis[pivot]
            else:
                basis[pivot] = vector
                break
    return len(basis)


def run(repeats: int = 100) -> dict[str, object]:
    """Run deterministic structured-design and paired random-rank comparisons."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    rows = build_evaluation_rows()
    active_ids = tuple(
        input_mask
        for input_mask in range(1 << DIMENSIONS)
        if input_mask.bit_count() <= MAX_DEGREE
    )
    active_rank = gf2_rank(rows, active_ids)
    if len(active_ids) != TERM_COUNT or active_rank != TERM_COUNT:
        raise AssertionError("structured low-weight design must be a full-rank basis")

    random_baselines = []
    for sample_count in (93, 96, 100, 112, 128):
        ranks = [
            gf2_rank(
                rows,
                random.Random(seed).sample(range(1 << DIMENSIONS), sample_count),
            )
            for seed in range(repeats)
        ]
        full_rank_count = sum(rank == TERM_COUNT for rank in ranks)
        random_baselines.append({
            "queries": sample_count,
            "seeds": repeats,
            "full_rank_count": full_rank_count,
            "full_rank_rate": full_rank_count / repeats,
            "mean_rank": sum(ranks) / repeats,
            "minimum_rank": min(ranks),
            "maximum_rank": max(ranks),
        })

    return {
        "config": {
            "dimensions": DIMENSIONS,
            "maximum_degree": MAX_DEGREE,
            "unknown_coefficients": TERM_COUNT,
            "random_seeds": repeats,
        },
        "structured_design": {
            "rule": "all inputs with Hamming weight <= 3",
            "queries": len(active_ids),
            "rank": active_rank,
            "full_rank": True,
        },
        "random_baselines": random_baselines,
        "interpretation": (
            "This is a fixed structured experimental design, not an adaptive "
            "policy that chooses each next query from observed labels."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
