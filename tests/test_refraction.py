"""
test_refraction.py — Verify that refract() satisfies Snell's law:
    n1 * sin(θ1) = n2 * sin(θ2)

Also verifies the total-internal-reflection condition check.
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vec3 import Vec3, refract, unit_vector, dot


class TestRefraction:
    def test_snell_law_air_to_glass(self):
        """
        sin(θ1)/sin(θ2) must equal n2/n1 for air→glass at 30°.
        Expected ratio: 1.5 (n2=1.5, n1=1.0).
        """
        n1 = 1.0
        n2 = 1.5
        eta = n1 / n2  # etai_over_etat

        theta1 = math.radians(30)
        incident = unit_vector(Vec3(math.sin(theta1), -math.cos(theta1), 0))
        normal = Vec3(0, 1, 0)

        refracted = refract(incident, normal, eta)

        cos2 = abs(dot(refracted, -normal))
        theta2 = math.acos(min(cos2, 1.0))

        ratio = math.sin(theta1) / math.sin(theta2)
        assert abs(ratio - n2 / n1) < 1e-6, (
            f"Snell ratio={ratio:.8f}, expected={n2/n1}"
        )

    def test_snell_law_glass_to_air(self):
        """
        Glass→air at 10°: sin(θ1)/sin(θ2) must equal 1.0/1.5.
        """
        n1 = 1.5   # inside glass
        n2 = 1.0   # outside (air)
        eta = n1 / n2  # etai_over_etat (>1, so TIR possible at steep angles)

        theta1 = math.radians(10)  # well below critical angle
        incident = unit_vector(Vec3(math.sin(theta1), -math.cos(theta1), 0))
        normal = Vec3(0, 1, 0)

        refracted = refract(incident, normal, eta)

        cos2 = abs(dot(refracted, -normal))
        theta2 = math.acos(min(cos2, 1.0))

        ratio = math.sin(theta1) / math.sin(theta2)
        expected = n2 / n1
        assert abs(ratio - expected) < 1e-6, (
            f"Snell ratio={ratio:.8f}, expected={expected}"
        )

    def test_normal_incidence_no_bending(self):
        """
        At θ1 = 0 (normal incidence) the refracted ray must stay straight.
        """
        incident = Vec3(0, -1, 0)  # straight down
        normal   = Vec3(0,  1, 0)  # straight up
        refracted = refract(incident, normal, 1.0 / 1.5)

        # Should still point straight down
        assert abs(refracted.x) < 1e-9
        assert refracted.y < 0
        assert abs(refracted.z) < 1e-9

    def test_total_internal_reflection_condition(self):
        """
        For glass→air (n1=1.5, n2=1.0) the critical angle is asin(1/1.5)≈41.8°.
        5° above that angle, eta*sin(θ) must exceed 1.0.
        (The Dielectric material is responsible for routing to reflect(); this
        test only verifies that the TIR condition is detectable.)
        """
        n1 = 1.5
        n2 = 1.0
        theta_c = math.asin(n2 / n1)  # critical angle ≈ 41.8°
        theta_above = theta_c + math.radians(5)

        eta = n1 / n2
        sin_t = eta * math.sin(theta_above)

        assert sin_t > 1.0, (
            f"sin_t={sin_t:.6f} should exceed 1.0 to trigger TIR"
        )

    def test_refracted_ray_is_unit_length(self):
        """
        refract() should return a unit vector (Snell requires it geometrically).
        """
        theta1 = math.radians(25)
        incident = unit_vector(Vec3(math.sin(theta1), -math.cos(theta1), 0))
        normal   = Vec3(0, 1, 0)
        refracted = refract(incident, normal, 1.0 / 1.5)

        assert abs(refracted.length() - 1.0) < 1e-6, (
            f"Refracted ray length={refracted.length():.9f}, expected 1.0"
        )
