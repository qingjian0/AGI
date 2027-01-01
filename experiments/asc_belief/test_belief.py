import unittest

from agi_ai.asc_belief import Belief


class FilterTests(unittest.TestCase):
    def test_noisy_odds(self):
        agent = Belief([(0,0),(1,0),(2,0)], [], (2,0), .1)
        agent.update(1)
        self.assertAlmostEqual(agent.marginal(1)[0,0], .9)
        agent.update(3, 0)
        self.assertEqual(agent.marginal(1), {(1,0): 1.})

    def test_map_evidence(self):
        agent = Belief([(0,0),(1,0)], [(0,1)], (1,0), 0.)
        agent.update(5)
        self.assertEqual(agent.marginal(0), {1: 1.})
        self.assertEqual(agent.marginal(1), {(0,0): 1.})

    def test_out_of_family(self):
        agent = Belief([(0,0),(1,0)], [], (1,0), 0.)
        with self.assertRaises(ValueError):
            agent.update(15)
