"""Regularization primitives for flat dense layers."""
from math import isfinite
from random import Random


def dropout(x: list[float], p: float, rng: Random, training: bool = True
            ) -> tuple[list[float], list[float]]:
    """Return activations and the diagonal Jacobian."""
    if not 0 <= p < 1:
        raise ValueError("Expected 0 <= p < 1")
    mask = [1.0] * len(x)
    if training:
        mask = [0.0 if rng.random() < p else 1/(1-p) for _ in x]
    return [a*b for a, b in zip(x, mask)], mask


def l2(layer: list[float], inputs: int, strength: float) -> tuple[float, list[float]]:
    """Return half squared weight norm times strength and its gradient."""
    if inputs < 1 or not layer or len(layer) % (inputs+1):
        raise ValueError("Invalid layer shape")
    if not isfinite(strength) or strength < 0:
        raise ValueError("Invalid penalty")
    grad = [strength*w if i % (inputs+1) else 0.0 for i, w in enumerate(layer)]
    return sum(w*g for w, g in zip(layer, grad))/2, grad
