"""
camera.py — Perspective camera with depth-of-field (thin lens model).

The lens radius controls the aperture (blur amount); aperture=0 gives a
pinhole camera (everything in focus).

Coordinate frame:
  w — points from lookat toward lookfrom (backward)
  u — points right
  v — points up
"""
import math

from src.vec3 import Vec3, cross, unit_vector, random_in_unit_disk
from src.ray import Ray


class Camera:
    """
    Thin-lens perspective camera.

    Parameters
    ----------
    lookfrom     : eye position
    lookat       : point the camera aims at
    vup          : world up vector (usually Vec3(0,1,0))
    vfov         : vertical field of view, in degrees
    aspect_ratio : width / height
    aperture     : lens diameter (0 = pinhole, no blur)
    focus_dist   : distance to the plane of perfect focus
    """

    def __init__(
        self,
        lookfrom: Vec3,
        lookat: Vec3,
        vup: Vec3,
        vfov: float,
        aspect_ratio: float,
        aperture: float,
        focus_dist: float,
    ):
        theta = math.radians(vfov)
        h = math.tan(theta / 2.0)
        viewport_height = 2.0 * h
        viewport_width = aspect_ratio * viewport_height

        # Build orthonormal camera basis
        w = unit_vector(lookfrom - lookat)  # backward
        u = unit_vector(cross(vup, w))       # right
        v = cross(w, u)                      # up

        self.origin = lookfrom
        self.horizontal = focus_dist * viewport_width * u
        self.vertical = focus_dist * viewport_height * v
        self.lower_left = (
            self.origin
            - self.horizontal / 2.0
            - self.vertical / 2.0
            - focus_dist * w
        )
        self.lens_radius = aperture / 2.0
        self.u = u
        self.v = v

    def get_ray(self, s: float, t: float) -> Ray:
        """
        Generate a ray through viewport coordinate (s, t) in [0,1]².
        When aperture > 0 the ray origin is jittered on the lens disk,
        producing depth-of-field blur.
        """
        rd = self.lens_radius * random_in_unit_disk()
        offset = self.u * rd.x + self.v * rd.y

        origin = self.origin + offset
        direction = (
            self.lower_left
            + s * self.horizontal
            + t * self.vertical
            - self.origin
            - offset
        )
        return Ray(origin, direction)
