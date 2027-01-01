import unittest

from agi_ai.asc_particles import Particles


class ParticleTests(unittest.TestCase):
    def test_split_and_independence(self):
        agent = Particles([(2,0)], [(0,0),(1,0)], (2,0), .1, 4, 0)
        agent.pool = [((0,0), {(0,0): 1.}, 1.)]
        moved, blocked = agent.advance(0)
        self.assertEqual((moved[2], blocked[2]), (.75,.25))
        self.assertEqual(moved[1][1,0], 1.)
        self.assertEqual(blocked[1][1,0], 0.)
        self.assertNotIn((1,0), agent.pool[0][1])

    def test_sensor_posterior(self):
        agent = Particles([(0,0),(1,0)], [(0,1)], (1,0), .1, 8, 1)
        agent.pool = [((0,0), {}, 1.)]
        agent.update(5)
        self.assertAlmostEqual(agent.occupancy((0,1)), .675/.7)

    def test_bound_and_recovery(self):
        agent = Particles([(0,0),(1,0),(2,0)], [], (2,0), .1, 1, 0)
        agent.update(1)
        self.assertEqual(len(agent.pool), 1)
        agent.pool = [((1,0), {}, 1.)]
        agent.update(1, 0)
        self.assertEqual(agent.restarts, 1)
        self.assertAlmostEqual(sum(agent.positions().values()), 1.)
