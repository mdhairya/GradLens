"""Scalar reverse mode with local derivatives captured at forward time."""
from __future__ import annotations

import math


class Scalar:
    """A graph node and its most recent reachable gradient."""

    def __init__(self, value: float, edges: tuple[tuple[Scalar, float], ...] = ()):
        self.value = value
        self.edges = edges
        self.grad = 0.0

    def __add__(self, other: Scalar) -> Scalar:
        return Scalar(self.value + other.value, ((self, 1.), (other, 1.)))

    def __mul__(self, other: Scalar) -> Scalar:
        return Scalar(self.value * other.value, ((self, other.value), (other, self.value)))

    def tanh(self) -> Scalar:
        """Hyperbolic tangent activation."""
        y = math.tanh(self.value)
        return Scalar(y, ((self, 1 - y*y),))

    def backward(self) -> None:
        """Reset reachable nodes and differentiate this output."""
        order = []
        seen = set()
        stack = [(self, False)]
        while stack:
            node, finished = stack.pop()
            if finished:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                node.grad = 0.
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.edges)

        self.grad = 1.
        for node in reversed(order):
            for parent, derivative in node.edges:
                parent.grad += node.grad * derivative
