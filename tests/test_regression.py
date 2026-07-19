"""
test_regression.py — Pixel-level regression test via SHA-256 of the PPM file.

A mini scene (3 spheres, 16x9 px, 4 samples, depth 10) is rendered with a
fixed random seed. The SHA-256 of the resulting PPM is compared against a
stored reference.

On the very first run the reference file does not exist; the test creates it
and passes. Subsequent runs compare against that reference.

To regenerate the reference intentionally:
    python tests/test_regression.py --generate-ref
"""
import hashlib
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vec3 import Vec3
from src.hittable.sphere import Sphere
from src.hittable.hittable_list import HittableList
from src.material.lambertian import Lambertian
from src.material.metal import Metal
from src.camera import Camera
from src.render import render

REF_HASH_FILE = os.path.join(os.path.dirname(__file__), "ref_ppm_hash.txt")

# ---- Scene definition ------------------------------------------------


def _build_mini_scene() -> HittableList:
    world = HittableList()
    world.add(Sphere(Vec3(0, -100.5, -1), 100, Lambertian(Vec3(0.8, 0.8, 0.0))))
    world.add(Sphere(Vec3(0,  0,     -1), 0.5, Lambertian(Vec3(0.1, 0.2, 0.5))))
    world.add(Sphere(Vec3(1,  0,     -1), 0.5, Metal(Vec3(0.8, 0.6, 0.2), 0.0)))
    return world


def _render_mini() -> str:
    """Render the mini scene and return the SHA-256 hex digest of the PPM."""
    random.seed(42)
    world = _build_mini_scene()

    cam = Camera(
        lookfrom=Vec3(0, 0, 0),
        lookat=Vec3(0, 0, -1),
        vup=Vec3(0, 1, 0),
        vfov=90,
        aspect_ratio=16.0 / 9.0,
        aperture=0.0,
        focus_dist=1.0,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ppm_path = os.path.join(tmpdir, "mini.ppm")
        png_path = os.path.join(tmpdir, "mini.png")
        render(world, cam, 16, 9, 4, 10, ppm_path, png_path)
        with open(ppm_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

# ---- pytest test -----------------------------------------------------


def test_regression():
    """
    Render a deterministic mini-scene and compare the PPM hash.

    First run: creates the reference hash file and passes.
    Subsequent runs: compare against the stored hash.
    """
    if not os.path.exists(REF_HASH_FILE):
        # Auto-generate reference on first run
        hash_val = _render_mini()
        with open(REF_HASH_FILE, "w") as f:
            f.write(hash_val)
        print(f"\nReference hash created: {hash_val}")
        return  # pass on first run

    with open(REF_HASH_FILE) as f:
        ref = f.read().strip()

    actual = _render_mini()
    assert actual == ref, (
        f"Regression detected!\n"
        f"  actual:   {actual}\n"
        f"  expected: {ref}\n"
        "If the change is intentional, delete tests/ref_ppm_hash.txt "
        "and re-run to regenerate."
    )

# ---- CLI helper ------------------------------------------------------

if __name__ == "__main__":
    if "--generate-ref" in sys.argv:
        h = _render_mini()
        with open(REF_HASH_FILE, "w") as f:
            f.write(h)
        print(f"Reference hash saved to {REF_HASH_FILE}:\n  {h}")
    else:
        test_regression()
        print("Regression test passed.")
