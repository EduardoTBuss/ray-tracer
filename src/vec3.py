"""
vec3.py — 3D vector class backed by NumPy.
All arithmetic produces new Vec3 instances; no in-place mutation.
"""
import math
import random
import numpy as np


class Vec3:
    """Immutable-ish 3-component vector stored as a float64 NumPy array."""

    __slots__ = ("_v",)

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self._v = np.array([x, y, z], dtype=np.float64)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def x(self) -> float:
        return float(self._v[0])

    @property
    def y(self) -> float:
        return float(self._v[1])

    @property
    def z(self) -> float:
        return float(self._v[2])

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other: "Vec3") -> "Vec3":
        if isinstance(other, Vec3):
            v = self._v + other._v
            return Vec3(v[0], v[1], v[2])
        return NotImplemented

    def __radd__(self, other: "Vec3") -> "Vec3":
        return self.__add__(other)

    def __sub__(self, other: "Vec3") -> "Vec3":
        if isinstance(other, Vec3):
            v = self._v - other._v
            return Vec3(v[0], v[1], v[2])
        return NotImplemented

    def __mul__(self, other) -> "Vec3":
        if isinstance(other, (int, float)):
            v = self._v * other
            return Vec3(v[0], v[1], v[2])
        if isinstance(other, Vec3):
            # component-wise product
            v = self._v * other._v
            return Vec3(v[0], v[1], v[2])
        return NotImplemented

    def __rmul__(self, other) -> "Vec3":
        return self.__mul__(other)

    def __truediv__(self, scalar) -> "Vec3":
        if isinstance(scalar, (int, float)):
            v = self._v / scalar
            return Vec3(v[0], v[1], v[2])
        return NotImplemented

    def __neg__(self) -> "Vec3":
        return Vec3(-self._v[0], -self._v[1], -self._v[2])

    # ------------------------------------------------------------------
    # Vector operations
    # ------------------------------------------------------------------

    def dot(self, other: "Vec3") -> float:
        return float(np.dot(self._v, other._v))

    def cross(self, other: "Vec3") -> "Vec3":
        v = np.cross(self._v, other._v)
        return Vec3(v[0], v[1], v[2])

    def length(self) -> float:
        return float(np.linalg.norm(self._v))

    def length_squared(self) -> float:
        return float(np.dot(self._v, self._v))

    def normalize(self) -> "Vec3":
        """Return the unit vector (alias for unit_vector behaviour)."""
        l = self.length()
        if l == 0.0:
            return Vec3(0.0, 0.0, 0.0)
        return self / l

    def to_array(self) -> np.ndarray:
        return self._v.copy()

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"Vec3({self.x:.6f}, {self.y:.6f}, {self.z:.6f})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Vec3):
            return NotImplemented
        return np.allclose(self._v, other._v)


# ======================================================================
# Module-level functions
# ======================================================================


def dot(a: Vec3, b: Vec3) -> float:
    """Dot product of two vectors."""
    return a.dot(b)


def cross(a: Vec3, b: Vec3) -> Vec3:
    """Cross product of two vectors."""
    return a.cross(b)


def unit_vector(v: Vec3) -> Vec3:
    """Return the unit vector (normalised) of v."""
    return v.normalize()


def random_in_unit_sphere() -> Vec3:
    """
    Rejection-sample a point inside the unit sphere.
    Expected iterations: 1 / (pi/6) ≈ 1.91 per call.
    """
    while True:
        p = Vec3(
            random.uniform(-1.0, 1.0),
            random.uniform(-1.0, 1.0),
            random.uniform(-1.0, 1.0),
        )
        if p.length_squared() < 1.0:
            return p


def random_unit_vector() -> Vec3:
    """Return a unit vector uniformly distributed on the unit sphere surface."""
    return unit_vector(random_in_unit_sphere())


def random_in_unit_disk() -> Vec3:
    """
    Rejection-sample a point inside the unit disk (z = 0).
    Used for depth-of-field lens sampling.
    """
    while True:
        p = Vec3(
            random.uniform(-1.0, 1.0),
            random.uniform(-1.0, 1.0),
            0.0,
        )
        if p.x * p.x + p.y * p.y < 1.0:
            return p


def reflect(v: Vec3, n: Vec3) -> Vec3:
    """
    Specular reflection: R = v - 2 * dot(v, n) * n
    v is the incident direction, n is the unit normal.
    """
    return v - 2.0 * dot(v, n) * n


def refract(uv: Vec3, n: Vec3, etai_over_etat: float) -> Vec3:
    """
    Snell's law (vector form).
    uv  — unit incident direction
    n   — unit surface normal (pointing away from the surface, toward incident side)
    etai_over_etat — ratio n1/n2
    """
    cos_theta = min(dot(-uv, n), 1.0)
    r_out_perp = etai_over_etat * (uv + cos_theta * n)
    r_out_parallel = -math.sqrt(abs(1.0 - r_out_perp.length_squared())) * n
    return r_out_perp + r_out_parallel
