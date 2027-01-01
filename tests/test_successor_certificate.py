import itertools
import random
import unittest

from agi_ai.family_certificate import certify_mapping
from agi_ai.numeric_cognition import Mapping, Observation
from agi_ai.sequential_evidence import Calibration
from agi_ai.successor_certificate import certify_successor, successor_queries


class SuccessorCertificateTests(unittest.TestCase):
    def test_agreement_implies_identity_exhaustively(self):
        for size in (2, 3, 4):
            symbols = bytes(range(size))
            maps = tuple(Mapping(symbols, p) for p in itertools.permutations(range(size)))
            for proposal in maps:
                queries = successor_queries(proposal)
                self.assertEqual(len(queries), size)
                signature = tuple(proposal.predict(q) for q in queries)
                matching = [m for m in maps if tuple(m.predict(q) for q in queries) == signature]
                self.assertEqual(matching, [proposal])

    def test_matches_enumeration(self):
        maps = tuple(Mapping(b"0123", p) for p in itertools.permutations(range(4)))
        truth = maps[7]
        calibration = Calibration(.2, 128)

        def observe(q):
            return Observation(q, *truth.predict(q))

        for proposal in maps:
            fast = certify_successor(proposal, observe, calibration)
            slow = certify_mapping(proposal, observe, calibration)
            self.assertEqual(fast.accepted, slow.accepted)
            self.assertEqual(fast.accepted, proposal == truth)

    def test_large_alphabet_and_noise(self):
        rng = random.Random(42)
        values = list(range(32))
        rng.shuffle(values)
        truth = Mapping(bytes(range(32)), tuple(values))
        calibration = Calibration(.2, 128)

        def observe(q):
            result, carry = truth.predict(q)
            if rng.random() < .1:
                carry = 1 - carry
            return Observation(q, result, carry)

        result = certify_successor(truth, observe, calibration)
        self.assertTrue(result.accepted)
        self.assertEqual(len(result.probes), 32)
        self.assertGreater(result.family_size, 720)

    def test_budget_and_uncalibrated(self):
        proposal = Mapping(b"01", (0, 1))

        def observe(q):
            return Observation(q, *proposal.predict(q))

        self.assertFalse(certify_successor(proposal, observe, Calibration(None, 0)).accepted)
        self.assertFalse(certify_successor(proposal, observe, Calibration(.2, 128),
                                           budget=1).accepted)
