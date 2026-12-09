"""Full-batch MLP training with per-layer gradient diagnostics."""
from math import hypot, isfinite, sqrt, tanh
from random import Random
from statistics import mean


def clip(gradients, maximum):
    if not isfinite(maximum) or maximum <= 0:
        raise ValueError("clip threshold must be finite and positive")
    total = hypot(*(x for group in gradients for x in group))
    scale = min(1.0, maximum / total) if total else 1.0
    return [[x * scale for x in group] for group in gradients], total


class MLP:
    def __init__(self, widths, activation="tanh", seed=8):
        if len(widths) < 2 or any(type(n) is not int or n < 1 for n in widths) or widths[-1] != 1:
            raise ValueError("Expected positive widths and a scalar output")
        if activation not in ("tanh", "relu"):
            raise ValueError("Unknown activation")
        self.widths, self.activation = tuple(widths), activation
        rng = Random(seed)
        self.layers = [
            [rng.gauss(0, 1 / sqrt(inputs)) if i % (inputs + 1) else 0.0
             for i in range(outputs * (inputs + 1))]
            for inputs, outputs in zip(widths, widths[1:])
        ]

    def forward(self, x):
        if len(x) != self.widths[0] or not all(map(isfinite, x)):
            raise ValueError("Input must be finite and match model width")
        states = [x]
        for level, (inputs, outputs, weights) in enumerate(zip(self.widths, self.widths[1:], self.layers)):
            row = [1, *states[-1]]
            values = [sum(a * b for a, b in zip(row, weights[j * (inputs + 1):]))
                      for j in range(outputs)]
            if level < len(self.layers) - 1:
                values = [tanh(v) if self.activation == "tanh" else max(0.0, v) for v in values]
            states.append(values)
        return states

    def step(self, dataset, rate=0.1, limit=1.0, *, vanish=1e-6, explode=10):
        if not dataset or not all(map(isfinite, (rate, vanish, explode))) or not (rate > 0 and 0 < vanish < explode):
            raise ValueError("Expected data, positive rate and ordered gradient thresholds")
        grads = [[0.0] * len(layer) for layer in self.layers]
        errors = []
        for example, target in dataset:
            states = self.forward(example)
            error = states[-1][0] - target
            errors.append(error * error)
            delta = [2 * error / len(dataset)]
            for level in reversed(range(len(self.layers))):
                layer = self.layers[level]
                row = [1, *states[level]]
                stride = len(row)
                for i, d in enumerate(delta):
                    for j, x in enumerate(row):
                        grads[level][i * stride + j] += d * x
                if level:
                    derivative = [1 - v * v if self.activation == "tanh" else float(v > 0)
                                  for v in states[level]]
                    delta = [slope * sum(layer[i * stride + j + 1] * d for i, d in enumerate(delta))
                             for j, slope in enumerate(derivative)]
        clipped, global_norm = clip(grads, limit)
        if not isfinite(global_norm):
            raise ValueError("Nonfinite gradient; training stopped")
        norms = [hypot(*group) for group in grads]
        report = {"loss": mean(errors), "gradient_norms": norms, "global_norm": global_norm,
                  "weight_means": [mean(layer) for layer in self.layers],
                  "weight_rms": [hypot(*layer) / sqrt(len(layer)) for layer in self.layers],
                  "clip_applied": global_norm > limit,
                  "flags": ["vanishing" if norm < vanish else "exploding" if norm > explode else "ok"
                            for norm in norms]}
        for layer, updates in zip(self.layers, clipped):
            for i, value in enumerate(updates):
                layer[i] -= rate * value
        return report


def experiment(activation):
    rng = Random(17)
    coordinates = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(64)]
    dataset = [(x, x[0] + x[1]) for x in coordinates]
    model = MLP((2, 8, 4, 1), activation)
    return [model.step(dataset) for _ in range(60)]


if __name__ == "__main__":
    for activation in ("tanh", "relu"):
        first, *_, last = experiment(activation)
        print(activation, f"loss {first['loss']:.5f} -> {last['loss']:.5f}",
              "final gradient norms", [round(x, 5) for x in last["gradient_norms"]])
