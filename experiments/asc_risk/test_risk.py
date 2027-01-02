import unittest

from agi_ai.asc_risk import Risk


class RiskTests(unittest.TestCase):
    def test_mixture(self):
        agent = Risk([(2,0)], [(0,0),(1,0)], (2,0), .1, 128, 0, skills=[])
        agent.pool = [((0,0), {(1,0): .5}, .6), ((1,0), {}, .4)]
        self.assertAlmostEqual(agent.clearance([(1,0)]), .7)
        self.assertAlmostEqual(agent.clearance([(1,0),(2,0)]), .3)

    def test_interrupt(self):
        agent = Risk([(0,0),(1,0)], [], (1,0), .1, 128, 0, skills=[])
        agent.update(1)
        agent.pending = (1,)
        self.assertEqual(agent.choose(), 0)
        self.assertEqual(agent.stats["interrupts"], 1)
        self.assertEqual(agent.visits.total(), 1)
