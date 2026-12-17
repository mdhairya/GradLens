import unittest
import adaptive as m


class Tests(unittest.TestCase):
    def test_constant_gradient(self):
        opt = m.Optimizer("adam", 0.1)
        w = [1., 2.]
        for _ in range(3):
            w = opt.step(w, [2., -1.])
        self.assertAlmostEqual(w[0], 0.7)
        self.assertAlmostEqual(w[1], 2.3)

    def test_rms(self):
        opt = m.Optimizer("rmsprop", 1.)
        self.assertAlmostEqual(opt.step([0.], [2.])[0], -2/(0.4**0.5+1e-8))
        with self.assertRaises(ValueError):
            opt.step([1.], [])
