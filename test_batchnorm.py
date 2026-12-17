import unittest
import batchnorm as m


class Tests(unittest.TestCase):
    def test_difference(self):
        x, g = [1., 3., -2.], [2., 0., 1.]

        def loss(v):
            return sum(a*b for a, b in zip(g, m.normalize(v)[0]))

        for i, grad in enumerate(m.normalize(x)[1](g)):
            left, right = x.copy(), x.copy()
            left[i] -= 1e-5
            right[i] += 1e-5
            self.assertAlmostEqual(grad, (loss(right)-loss(left))/2e-5)

    def test_constant(self):
        z, back = m.normalize([2., 2.])
        self.assertEqual(z, [0, 0])
        self.assertEqual(back([1, 1]), [0, 0])
