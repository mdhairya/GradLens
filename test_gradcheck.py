import unittest
import gradcheck as m


class Tests(unittest.TestCase):
    def test_hidden(self):
        net = m.MLP([2, 3, 2, 1])
        before = m.deepcopy(net.layers)
        self.assertLess(m.check(net, [([1., 2.], 1.), ([0., 1.], -1.)]), 1e-7)
        self.assertEqual(net.layers, before)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.check(m.MLP([1, 1]), [], 0)
