import unittest
import regularize as m


class Tests(unittest.TestCase):
    def test_mask(self):
        rng = m.Random(1)
        self.assertEqual(m.dropout([3, 4], .5, rng), ([0, 8], [0, 2]))
        self.assertEqual(m.dropout([3], .5, rng, False), ([3], [1]))

    def test_bias(self):
        self.assertEqual(m.l2([7, 2, 8, -4], 1, .5), (5, [0, 1, 0, -2]))
        with self.assertRaises(ValueError):
            m.l2([2], 1, 1)
