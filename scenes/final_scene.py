"""
final_scene.py — The iconic "Ray Tracing in One Weekend" scene.

Three hero spheres (glass, diffuse, metal) surrounded by dozens of small
random spheres on a grey Lambertian ground plane.

Run from the project root:
    python scenes/final_scene.py

Output written to output/final_scene.{ppm,png}
"""
import sys
import os
import random

# Allow running from project root or from inside scenes/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vec3 import Vec3
from src.hittable.sphere import Sphere
from src.hittable.hittable_list import HittableList
from src.material.lambertian import Lambertian
from src.material.metal import Metal
from src.material.dielectric import Dielectric
from src.camera import Camera
from src.render_numba import render  # Numba JIT-compiled kernel (~100x faster)


def build_scene() -> HittableList:
    """
    Construct the final scene deterministically using random.seed(42).
    Returns a HittableList ready for rendering.
    """
    world = HittableList()

    # Large grey ground sphere
    world.add(Sphere(Vec3(0, -1000, 0), 1000, Lambertian(Vec3(0.5, 0.5, 0.5))))

    # Random small spheres
    random.seed(42)
    for a in range(-5, 5):
        for b in range(-5, 5):
            choose_mat = random.random()
            center = Vec3(
                a + 0.9 * random.random(),
                0.2,
                b + 0.9 * random.random(),
            )
            # Keep away from the three hero spheres
            if (center - Vec3(4, 0.2, 0)).length() > 0.9:
                if choose_mat < 0.6:
                    # Diffuse
                    albedo = Vec3(
                        random.random() * random.random(),
                        random.random() * random.random(),
                        random.random() * random.random(),
                    )
                    world.add(Sphere(center, 0.2, Lambertian(albedo)))
                elif choose_mat < 0.85:
                    # Metal
                    albedo = Vec3(
                        0.5 + 0.5 * random.random(),
                        0.5 + 0.5 * random.random(),
                        0.5 + 0.5 * random.random(),
                    )
                    fuzz = random.random() * 0.3
                    world.add(Sphere(center, 0.2, Metal(albedo, fuzz)))
                else:
                    # Glass
                    world.add(Sphere(center, 0.2, Dielectric(1.5)))

    # Three hero spheres
    world.add(Sphere(Vec3(0,  1, 0), 1.0, Dielectric(1.5)))                        # glass
    world.add(Sphere(Vec3(-4, 1, 0), 1.0, Lambertian(Vec3(0.4, 0.2, 0.1))))       # brown diffuse
    world.add(Sphere(Vec3(4,  1, 0), 1.0, Metal(Vec3(0.7, 0.6, 0.5), 0.0)))       # polished metal

    return world


if __name__ == "__main__":
    # ---- Image settings ----
    ASPECT_RATIO = 16.0 / 9.0
    IMAGE_WIDTH = 400
    IMAGE_HEIGHT = int(IMAGE_WIDTH / ASPECT_RATIO)
    SAMPLES_PER_PIXEL = 100
    MAX_DEPTH = 50

    world = build_scene()

    cam = Camera(
        lookfrom=Vec3(13, 2, 3),
        lookat=Vec3(0, 0, 0),
        vup=Vec3(0, 1, 0),
        vfov=20,
        aspect_ratio=ASPECT_RATIO,
        aperture=0.1,
        focus_dist=10.0,
    )

    # Ensure output directory exists (relative to project root)
    output_dir = os.path.join(os.path.dirname(__file__), "..", "output")
    os.makedirs(output_dir, exist_ok=True)

    ppm_path = os.path.join(output_dir, "final_scene.ppm")
    png_path = os.path.join(output_dir, "final_scene.png")

    render(
        world, cam,
        IMAGE_WIDTH, IMAGE_HEIGHT,
        SAMPLES_PER_PIXEL, MAX_DEPTH,
        ppm_path, png_path,
    )
