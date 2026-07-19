"""
test_reflection.py — Verify that the reflect() function obeys the law of reflection.

Law of reflection: angle of incidence == angle of reflection (both measured
from the surface normal).
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vec3 import Vec3, reflect, unit_vector, dot


class TestReflection:
    def test_reflection_preserves_angle(self):
        """
        For a unit incident vector at 45° to the normal (0,1,0), the
        reflected vector must also make a 45° angle with the normal.
        """
        n = Vec3(0, 1, 0)               # upward normal
        v = unit_vector(Vec3(1, -1, 0)) # 45° incident
        r = reflect(v, n)

        cos_in  = abs(dot(v, n))
        cos_out = abs(dot(r, n))
        assert abs(cos_in - cos_out) < 1e-9, (
            f"Angle mismatch: cos_in={cos_in:.9f}, cos_out={cos_out:.9f}"
        )

    def test_reflection_normal_direction(self):
        """
        Reflected ray must point away from the surface (positive y)
        when the incident ray goes downward and normal points up.
        """
        n = Vec3(0, 1, 0)
        v = Vec3(0.5, -0.5, 0)
        r = reflect(unit_vector(v), n)

        assert r.y > 0, f"Reflected ray should point up, got y={r.y}"

    def test_perpendicular_ray_reflects_straight_back(self):
        """
        A ray hitting the surface perpendicularly (v = (0,-1,0)) should
        reflect straight back (0,+1,0).
        """
        n = Vec3(0, 1, 0)
        v = Vec3(0, -1, 0)
        r = reflect(v, n)

        assert abs(r.x) < 1e-12
        assert abs(r.y - 1.0) < 1e-12
        assert abs(r.z) < 1e-12

    def test_reflection_preserves_length(self):
        """
        reflect() should not change the magnitude of the vector.
        """
        n = Vec3(0, 1, 0)
        v = unit_vector(Vec3(1, -2, 3))
        r = reflect(v, n)

        assert abs(v.length() - r.length()) < 1e-9, (
            f"|v|={v.length()}, |r|={r.length()}"
        )

    def test_reflection_formula_identity(self):
        """
        Direct check: R = v - 2*dot(v,n)*n for an arbitrary case.
        """
        n = unit_vector(Vec3(1, 1, 0))
        v = unit_vector(Vec3(0, -1, 0))

        r_expected = v - 2.0 * dot(v, n) * n
        r_actual   = reflect(v, n)

        assert abs(r_actual.x - r_expected.x) < 1e-12
        assert abs(r_actual.y - r_expected.y) < 1e-12
        assert abs(r_actual.z - r_expected.z) < 1e-12
