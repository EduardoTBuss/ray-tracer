"""
sphere.py — Sphere geometry and ray-sphere intersection.

The HitRecord always stores a normal that points *against* the incoming ray
(front-face convention), which simplifies material shading code.
"""
import math
from dataclasses import dataclass, field
from src.vec3 import Vec3, dot


@dataclass
class HitRecord:
    """Stores all information about a ray-object intersection."""

    p: Vec3           # intersection point
    normal: Vec3      # outward or inward normal (always against the ray)
    material: object  # material at the hit point
    t: float          # ray parameter at the hit
    front_face: bool  # True if the ray hit the outer surface

    def set_face_normal(self, ray, outward_normal: Vec3) -> None:
        """
        Set the normal so it always opposes the ray direction.
        front_face is True when the ray is outside the object.
        """
        self.front_face = dot(ray.direction, outward_normal) < 0
        self.normal = outward_normal if self.front_face else -outward_normal


class Sphere:
    """An analytically defined sphere in 3-D space."""

    def __init__(self, center: Vec3, radius: float, material):
        self.center = center
        self.radius = radius
        self.material = material

    def hit(self, ray, t_min: float, t_max: float):
        """
        Solve |P(t) - C|^2 = r^2 → quadratic in t.

        Returns a HitRecord on intersection within [t_min, t_max],
        or None on miss.

        Complexity: O(1) — closed-form quadratic solution.
        """
        oc = ray.origin - self.center
        a = ray.direction.length_squared()
        half_b = dot(oc, ray.direction)
        c = oc.length_squared() - self.radius * self.radius
        discriminant = half_b * half_b - a * c

        if discriminant < 0:
            return None

        sqrtd = math.sqrt(discriminant)

        # Try the smaller root first (near intersection)
        root = (-half_b - sqrtd) / a
        if root < t_min or root > t_max:
            # Try the larger root (exit intersection)
            root = (-half_b + sqrtd) / a
            if root < t_min or root > t_max:
                return None

        # Build hit record
        p = ray.at(root)
        outward_normal = (p - self.center) / self.radius

        rec = HitRecord(
            p=p,
            normal=outward_normal,  # will be overwritten by set_face_normal
            material=self.material,
            t=root,
            front_face=True,        # will be overwritten
        )
        rec.set_face_normal(ray, outward_normal)
        return rec
