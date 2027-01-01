"""Exhaustive wrong-proposal tests in the four-symbol numeric family."""
import itertools
import json
import random

from agi_ai.family_certificate import certify_mapping
from agi_ai.mapping_verification import verify_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


def run():
    maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
    queries = tuple(Query(op, a, b, c) for op, a, b, c in
                    itertools.product("+-", b"0123", b"0123", range(2)))
    rng = random.Random(2027)
    calibration = Calibration(.2, 128)
    n = held_false = family_false = hard_held_false = hard_family_false = hard_n = 0
    for truth in maps:
        def observe(q, truth=truth):
            return Observation(q, *truth.predict(q))

        for proposal in maps:
            if proposal == truth:
                continue
            n += 1
            held = tuple(rng.sample(queries, 8))
            held_false += verify_mapping(proposal, held, observe, calibration).accepted
            family_false += certify_mapping(proposal, observe, calibration).accepted
            agreeing = [q for q in queries if truth.predict(q) == proposal.predict(q)]
            if len(agreeing) >= 8:
                hard_n += 1
                hard_held_false += verify_mapping(
                    proposal, tuple(agreeing[:8]), observe, calibration
                ).accepted
                hard_family_false += certify_mapping(proposal, observe, calibration).accepted
    return {"wrong_pairs": n, "random_held_false": held_false, "family_false": family_false,
                "adversarial_pairs": hard_n, "adversarial_held_false": hard_held_false,
                "adversarial_family_false": hard_family_false}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
