"""Apply independently to each feature column."""
from math import isfinite, sqrt
from statistics import mean
from typing import Callable


def normalize(x: list[float], eps: float = 1e-5
              ) -> tuple[list[float], Callable[[list[float]], list[float]]]:
    """Return normalized samples and a backward function."""
    if not x or not all(map(isfinite, x)) or not isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite samples and positive epsilon")
    center = mean(x)
    inv = 1/sqrt(mean((a-center)**2 for a in x) + eps)
    z = tuple((a-center)*inv for a in x)

    def backward(g: list[float]) -> list[float]:
        if len(g) != len(z):
            raise ValueError("Gradient shape mismatch")
        offset = mean(g)
        scale = mean(a*b for a, b in zip(g, z))
        return [inv*(a-offset-b*scale) for a, b in zip(g, z)]

    return list(z), backward
