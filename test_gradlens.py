import unittest
from gradlens import MLP, clip, experiment


class GradientTests(unittest.TestCase):
    def test_clipping(self):
        clipped, norm = clip([[3], [4]], 2)
        self.assertEqual(norm, 5)
        self.assertAlmostEqual(clipped[0][0], 1.2)
        self.assertAlmostEqual(clipped[1][0], 1.6)

    def test_known_gradient_and_flag(self):
        model = MLP([1, 1])
        model.layers[0][:] = [0, 0]
        report = model.step([([2], 3)], rate=0.1, limit=100)
        self.assertEqual(report["flags"], ["exploding"])
        self.assertAlmostEqual(model.layers[0][0], 0.6)
        self.assertAlmostEqual(model.layers[0][1], 1.2)

    def test_seeded_learning(self):
        for activation in ("tanh", "relu"):
            history = experiment(activation)
            self.assertLess(history[-1]["loss"], history[0]["loss"] * 0.3)
            self.assertEqual(len(history[-1]["weight_rms"]), 3)
