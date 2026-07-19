"""
lambertian.py — Ideal diffuse (Lambertian) material.

Scatter direction is the hit-point normal plus a random unit vector,
which approximates the cosine-weighted hemisphere distribution.
"""
from src.vec3 import Vec3, random_unit_vector
from src.ray import Ray


class Lambertian:
    """
    Perfectly diffuse material.
    albedo controls how much of each colour channel is retained per bounce.
    """

    def __init__(self, albedo: Vec3):
        self.albedo = albedo

    def scatter(self, ray_in, rec):
        """
        Produce a scattered ray in the hemisphere around the surface normal.

        Returns (scattered_ray, attenuation) on success,
        or (None, None) if the scatter direction degenerates.
        """
        scatter_dir = rec.normal + random_unit_vector()

        # Guard against degenerate scatter direction (near-zero vector)
        if scatter_dir.length_squared() < 1e-8:
            scatter_dir = rec.normal

        scattered = Ray(rec.p, scatter_dir)
        attenuation = self.albedo
        return scattered, attenuation
