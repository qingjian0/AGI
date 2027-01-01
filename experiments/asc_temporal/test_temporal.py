import unittest

from agi_ai.asc_temporal import Smoother, Temporal


def corridor(cls, lag=4):
    return cls([(0,0),(1,0),(2,0)], [], (2,0), .1, 128, 0, lag=lag)


class HistoryTests(unittest.TestCase):
    def test_nonarrival_revises_start(self):
        agent = corridor(Smoother)
        agent.update(3)
        self.assertAlmostEqual(agent.positions()[1,0], .9)
        agent.update(3, 0)
        self.assertEqual(next(agent.retrospect()), {(0,0): 1.})
        self.assertEqual(agent.positions(), {(1,0): 1.})

    def test_visit_credit(self):
        agent = corridor(Temporal)
        agent.update(3)
        agent.visits[(1,0), 0] = 1
        agent.update(3, 0)
        agent.choose()
        self.assertEqual(agent.visits[(0,0), 0], 1)
        self.assertEqual(agent.visits.total(), 2)

    def test_window_and_restart(self):
        agent = corridor(Smoother, lag=2)
        agent.update(1)
        for _ in range(5):
            agent.update(1, 3)
        self.assertEqual(len(agent.history), 2)
        for mass in agent.retrospect():
            self.assertAlmostEqual(mass.total(), 1.)
        agent.pool = [((1,0), {}, 1.)]
        agent.update(1, 0)
        self.assertFalse(agent.history)
