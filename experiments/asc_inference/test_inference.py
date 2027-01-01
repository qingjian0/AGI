import unittest

from agi_ai.asc_inference import Active


class InferenceTests(unittest.TestCase):
    def test_merge_and_prior(self):
        agent = Active([(2,0)], [(0,0),(1,0)], (2,0), .1, 128, 0)
        agent.pool = [((0,0), {(1,0): 0.}, .4), ((0,0), {}, .6)]
        [(p, grid, w)] = agent.advance(None)
        self.assertEqual((p, w), ((0,0), 1.))
        self.assertAlmostEqual(grid[1,0], .45)
        self.assertEqual(grid[0,0], 1.)

    def test_arrival_and_no_mutation(self):
        agent = Active([(0,0),(1,0)], [], (1,0), .1, 128, 0)
        agent.update(1)
        self.assertAlmostEqual(agent.value(0), 1.)
        self.assertEqual(agent.positions(), {(0,0): 1.})

    def test_noise_limits_discrimination(self):
        # North is blocked at both poses. East and west swap between them.
        for noise in (0., .1, .4):
            agent = Active([(0,0),(1,0),(2,0)], [], (1,0), noise, 128, 0)
            agent.pool = [((0,0), {}, .5), ((2,0), {}, .5)]
            self.assertAlmostEqual(agent.value(3), 1-noise)
