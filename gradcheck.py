"""Run python gradcheck.py to check and train a seeded model."""
from copy import deepcopy
from math import isfinite
from statistics import mean

from gradlens import MLP


def check(model: MLP, data: list[tuple[list[float], float]], h: float = 1e-5) -> float:
    """Return maximum absolute gradient error without touching model weights."""
    if not isfinite(h) or h <= 0:
        raise ValueError("Invalid difference step")
    probe = deepcopy(model)
    if probe.step(data, rate=1., limit=1e30)["clip_applied"]:
        raise ValueError("Cannot compare clipped gradients")
    trial = deepcopy(model)

    def loss() -> float:
        return mean((trial.forward(x)[-1][0]-y)**2 for x, y in data)

    errors = []
    for layer, updated in zip(trial.layers, probe.layers):
        for i, w in enumerate(layer):
            layer[i] = w+h
            plus = loss()
            layer[i] = w-h
            minus = loss()
            layer[i] = w
            errors.append(abs((plus-minus)/(2*h) - (w-updated[i])))
    if not all(map(isfinite, errors)):
        raise ValueError("Nonfinite difference")
    return max(errors)


if __name__ == "__main__":
    net = MLP([1, 3, 1], seed=4)
    examples = [([-1.], -1.), ([1.], 1.)]
    print(check(net, examples))
    for epoch in range(20):
        print(epoch, net.step(examples)["loss"])
