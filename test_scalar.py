import unittest

import math
from scalar import Scalar


class ScalarTests(unittest.TestCase):
    def test_shared_paths(self):
        def f(t):
            return math.tanh(t*t) + t*t*t

        x = Scalar(-0.6)
        square = x*x
        loss = square.tanh() + square*x
        h = 1e-5
        for _ in range(2):
            loss.backward()
            self.assertAlmostEqual(x.grad, (f(x.value+h)-f(x.value-h))/(2*h))

    def test_long_chain(self):
        x = y = Scalar(0.)
        for _ in range(2000):
            y = y.tanh()
        y.backward()
        self.assertEqual(x.grad, 1.)
