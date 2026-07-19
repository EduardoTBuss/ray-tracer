"""
test_intersection.py — Analytical ray-sphere intersection tests.

All cases have closed-form expected values so tests are deterministic.
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.vec3 import Vec3
from src.ray import Ray
from src.hittable.sphere import Sphere
from src.material.lambertian import Lambertian

MAT = Lambertian(Vec3(0.5, 0.5, 0.5))
EPS = 1e-4  # same T_MIN used by the renderer


class TestRaySphereIntersection:
    def test_ray_hits_sphere_head_on(self):
        """
        Ray from origin pointing at sphere centred at (0,0,-1) r=0.5.
        Expected t = 0.5 (front surface of sphere at z = -0.5).
        """
        sphere = Sphere(Vec3(0, 0, -1), 0.5, MAT)
        ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
        rec = sphere.hit(ray, EPS, math.inf)

        assert rec is not None, "Ray aimed at sphere should intersect"
        assert abs(rec.t - 0.5) < 1e-6, f"Expected t=0.5, got t={rec.t}"

    def test_ray_misses_sphere(self):
        """Ray displaced 2 units up should miss a sphere at (0,0,-1) r=0.5."""
        sphere = Sphere(Vec3(0, 0, -1), 0.5, MAT)
        ray = Ray(Vec3(0, 2, 0), Vec3(0, 0, -1))
        rec = sphere.hit(ray, EPS, math.inf)

        assert rec is None, "Displaced ray should miss the sphere"

    def test_ray_tangent_sphere(self):
        """
        Tangent ray should not raise an exception.
        Sphere at (0,1,0) r=1; ray from (-2,0,0) going +x is tangent at y=0.
        If it registers a hit, the intersection must be at y≈0.
        """
        sphere = Sphere(Vec3(0, 1, 0), 1.0, MAT)
        ray = Ray(Vec3(-2, 0, 0), Vec3(1, 0, 0))
        rec = sphere.hit(ray, EPS, math.inf)

        # Must not throw; tangent may or may not return a record
        if rec is not None:
            assert abs(rec.p.y) < 1e-4, (
                f"Tangent hit should be at y≈0, got y={rec.p.y}"
            )

    def test_t_min_avoids_self_intersection(self):
        """
        With t_min=EPS, a ray whose origin sits on the sphere surface
        should not record t≈0 (shadow acne guard).
        """
        sphere = Sphere(Vec3(0, 0, -1), 0.5, MAT)
        # Origin exactly on the front surface
        ray = Ray(Vec3(0, 0, -0.5), Vec3(0, 0, -1))
        rec = sphere.hit(ray, EPS, math.inf)

        if rec is not None:
            assert rec.t > EPS, (
                f"t={rec.t} is inside the shadow-acne guard zone"
            )

    def test_sphere_from_inside(self):
        """
        Ray starting inside the sphere should hit the back face
        (front_face = False, larger root).
        """
        sphere = Sphere(Vec3(0, 0, 0), 1.0, MAT)
        ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, 1))
        rec = sphere.hit(ray, EPS, math.inf)

        assert rec is not None, "Ray from inside sphere should hit back wall"
        assert not rec.front_face, "Hit from inside should set front_face=False"
        assert abs(rec.t - 1.0) < 1e-6, f"Expected t=1.0, got t={rec.t}"

    def test_t_max_clips_hit(self):
        """Intersection at t=0.5 should be culled when t_max=0.3."""
        sphere = Sphere(Vec3(0, 0, -1), 0.5, MAT)
        ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
        rec = sphere.hit(ray, EPS, 0.3)

        assert rec is None, "Hit beyond t_max should be culled"

    def test_hit_record_normal_faces_ray(self):
        """
        The HitRecord normal must always oppose the incoming ray direction
        (front-face convention enforced by set_face_normal).
        """
        sphere = Sphere(Vec3(0, 0, -1), 0.5, MAT)
        ray = Ray(Vec3(0, 0, 0), Vec3(0, 0, -1))
        rec = sphere.hit(ray, EPS, math.inf)

        assert rec is not None
        from src.vec3 import dot
        # Normal should oppose the ray: dot(direction, normal) < 0
        assert dot(ray.direction, rec.normal) < 0, (
            "Normal should oppose the ray direction"
        )
