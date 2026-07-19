"""
ray.py — A ray is a parametric half-line: P(t) = origin + t * direction.
"""
from src.vec3 import Vec3


class Ray:
    """Immutable ray defined by an origin point and a direction vector."""

    __slots__ = ("origin", "direction")

    def __init__(self, origin: Vec3, direction: Vec3):
        self.origin = origin
        self.direction = direction

    def at(self, t: float) -> Vec3:
        """Evaluate the ray at parameter t: P(t) = origin + t * direction."""
        return self.origin + t * self.direction

    def __repr__(self) -> str:
        return f"Ray(origin={self.origin}, direction={self.direction})"
