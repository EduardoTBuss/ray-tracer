"""
dielectric.py — Transparent dielectric material (glass, water, diamond…).

Implements Snell's law + Schlick's Fresnel approximation.
When total internal reflection occurs the ray reflects instead of refracting.
"""
import math
import random

from src.vec3 import Vec3, reflect, refract, unit_vector, dot
from src.ray import Ray


def reflectance(cosine: float, ref_idx: float) -> float:
    """
    Schlick's approximation for the Fresnel reflectance.
    Gives the probability that a ray is reflected (vs refracted).
    """
    r0 = ((1.0 - ref_idx) / (1.0 + ref_idx)) ** 2
    return r0 + (1.0 - r0) * (1.0 - cosine) ** 5


class Dielectric:
    """
    Glass-like material: refracts most rays, reflects some (Schlick / TIR).
    The attenuation is always (1,1,1) — perfect glass absorbs nothing.
    """

    def __init__(self, index_of_refraction: float):
        self.ir = index_of_refraction

    def scatter(self, ray_in, rec):
        """
        Decide whether the ray refracts or reflects at the surface.

        refraction_ratio is n1/n2:
          - From outside (front_face=True):  1.0 / ir   (air → glass)
          - From inside  (front_face=False): ir / 1.0   (glass → air)

        Returns (scattered_ray, attenuation) — attenuation is always white.
        """
        attenuation = Vec3(1.0, 1.0, 1.0)
        refraction_ratio = (1.0 / self.ir) if rec.front_face else self.ir

        unit_dir = unit_vector(ray_in.direction)
        cos_theta = min(dot(-unit_dir, rec.normal), 1.0)
        sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)

        # Total internal reflection: Snell has no real solution
        cannot_refract = refraction_ratio * sin_theta > 1.0

        if cannot_refract or reflectance(cos_theta, refraction_ratio) > random.random():
            direction = reflect(unit_dir, rec.normal)
        else:
            direction = refract(unit_dir, rec.normal, refraction_ratio)

        return Ray(rec.p, direction), attenuation
