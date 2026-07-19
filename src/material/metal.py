"""
metal.py — Specular (mirror-like) metallic material with optional fuzz.

fuzz = 0   → perfect mirror
fuzz = 1   → maximum roughness (scattered randomly inside unit sphere)
"""
from src.vec3 import Vec3, reflect, unit_vector, dot, random_in_unit_sphere
from src.ray import Ray


class Metal:
    """
    Metallic reflective material.
    fuzz perturbs the reflected direction by a random vector scaled by fuzz,
    simulating micro-surface roughness.
    """

    def __init__(self, albedo: Vec3, fuzz: float = 0.0):
        self.albedo = albedo
        self.fuzz = min(fuzz, 1.0)  # clamp to [0, 1]

    def scatter(self, ray_in, rec):
        """
        Reflect the incoming ray around the surface normal, optionally perturbed.

        Returns (scattered_ray, attenuation) when the scattered ray is on the
        correct side of the surface, or (None, None) otherwise.
        """
        reflected = reflect(unit_vector(ray_in.direction), rec.normal)
        scattered = Ray(rec.p, reflected + self.fuzz * random_in_unit_sphere())
        attenuation = self.albedo

        # Discard rays that go below the surface (can happen with high fuzz)
        if dot(scattered.direction, rec.normal) > 0:
            return scattered, attenuation
        return None, None
