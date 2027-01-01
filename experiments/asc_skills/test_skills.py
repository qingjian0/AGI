import unittest

from agi_ai.asc_skills import Controller, mine


class SkillTests(unittest.TestCase):
    def test_support(self):
        self.assertFalse(mine([(0,)*10], support=2))
        self.assertEqual(mine([(0,0), (0,0)], support=2), {(0,0): 2})

    def test_interrupt(self):
        nav = Controller({(x,y) for x in range(4) for y in range(2)}, [(0,0,0)], 81)
        self.assertEqual(nav.choose((0,0), (3,0), {(1,0): True}), 0)
        self.assertEqual(nav.stats["plans"], 0)
        self.assertEqual(nav.choose((1,0), (3,0), {(2,0): False}), 2)
        self.assertEqual(nav.stats["interrupts"], 1)
        self.assertEqual(nav.stats["plans"], 1)

    def test_changed_goal(self):
        nav = Controller({(i,0) for i in range(4)}, [(0,0,0)])
        nav.choose((0,0), (3,0), {})
        self.assertEqual(nav.choose((1,0), (0,0), {}), 1)
        self.assertEqual(nav.stats["interrupts"], 1)
