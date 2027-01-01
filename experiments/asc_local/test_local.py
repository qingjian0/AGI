import unittest

from agi_ai.asc_local import MapBank, Navigator


class MappingTests(unittest.TestCase):
    def test_stale_wall(self):
        nav = Navigator({(i,0) for i in range(4)}, {(2,0): False})
        action = nav.choose((0,0), (3,0), {(1,0): True})
        self.assertIsNotNone(action)
        self.assertEqual(nav.invalidations, 1)
        self.assertEqual(nav.seen, {(0,0): True, (1,0): True})
        self.assertFalse(nav.prior)

    def test_current_wall(self):
        nav = Navigator({(i,0) for i in range(3)}, {(1,0): True})
        self.assertIsNone(nav.choose((0,0), (2,0), {(1,0): False}))
        self.assertNotIn((1,0), nav.possible)
        self.assertEqual(nav.corrections, 1)

    def test_prefetch_isolation(self):
        bank = MapBank({(0,0)}, ("A", "B"), 1, "lru")
        nav = bank.start(bank.prefetch(), "B")
        nav.seen[(0,0)] = True
        bank.finish("B", nav)
        self.assertEqual(bank.prefetch(), ("B",))
        self.assertFalse(bank.start(bank.prefetch(), "A").prior)
        self.assertFalse(bank.start(("A",), "B").prior)
        self.assertTrue(bank.start(bank.prefetch(), "B").prior)
