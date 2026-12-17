"""Adaptive descent for a single flat layer."""
from math import sqrt, isfinite


class Optimizer:
    """Return new weights while retaining moments between steps."""

    def __init__(self, mode: str, rate: float = 0.001):
        if mode not in ("adam", "rmsprop") or not isfinite(rate) or rate <= 0:
            raise ValueError("Invalid optimizer or rate")
        self.mode, self.rate = mode, rate
        self.steps = 0
        self.mean = []
        self.square = []

    def step(self, weights: list[float], grad: list[float]) -> list[float]:
        """Apply one gradient with epsilon outside the square root."""
        n = len(weights)
        if not n or len(grad) != n or (self.steps and len(self.mean) != n):
            raise ValueError("Inconsistent parameter count")
        if not all(map(isfinite, weights + grad)):
            raise ValueError("Nonfinite input")
        if not self.steps:
            self.mean, self.square = [0.] * n, [0.] * n
        self.steps += 1
        adam = self.mode == "adam"
        beta = 0.999 if adam else 0.9
        result = []
        for i, g in enumerate(grad):
            self.mean[i] = 0.9*self.mean[i] + 0.1*g
            self.square[i] = beta*self.square[i] + (1-beta)*g*g
            direction = self.mean[i]/(1-0.9**self.steps) if adam else g
            variance = self.square[i]/(1-beta**self.steps) if adam else self.square[i]
            result.append(weights[i] - self.rate*direction/(sqrt(variance)+1e-8))
        return result
