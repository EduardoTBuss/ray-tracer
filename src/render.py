"""
render.py — Core rendering loop.

Key design decisions:
  T_MIN = 1e-4  — never 0, avoids shadow acne (self-intersection at t≈0)
  gamma = 2     — sqrt(colour) before writing, compensates for monitor gamma
  max_depth     — hard recursion cap prevents stack overflow on highly reflective scenes
"""
import math
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.vec3 import Vec3, unit_vector
from src.ray import Ray

# Minimum ray parameter — pushes the origin slightly off the surface to avoid
# false self-intersections ("shadow acne").
T_MIN = 1e-4


def ray_color(ray: Ray, world, depth: int) -> Vec3:
    """
    Trace a ray through the scene recursively.

    depth  — remaining bounce budget; returns black when exhausted.

    Background: linear interpolation between white and sky-blue based on
    the ray's y-component (t in [0,1]).
    """
    if depth <= 0:
        return Vec3(0.0, 0.0, 0.0)

    rec = world.hit(ray, T_MIN, math.inf)

    if rec is not None:
        scattered, attenuation = rec.material.scatter(ray, rec)
        if scattered is not None:
            child = ray_color(scattered, world, depth - 1)
            # component-wise multiplication (albedo modulation)
            return Vec3(
                attenuation.x * child.x,
                attenuation.y * child.y,
                attenuation.z * child.z,
            )
        return Vec3(0.0, 0.0, 0.0)

    # Background gradient: white (bottom) → sky blue (top)
    unit_dir = unit_vector(ray.direction)
    t = 0.5 * (unit_dir.y + 1.0)
    return (1.0 - t) * Vec3(1.0, 1.0, 1.0) + t * Vec3(0.5, 0.7, 1.0)


def render(
    world,
    camera,
    image_width: int,
    image_height: int,
    samples_per_pixel: int,
    max_depth: int,
    output_ppm: str,
    output_png: str,
) -> None:
    """
    Render the scene and write PPM + PNG files.

    Monte Carlo anti-aliasing: each pixel fires `samples_per_pixel` rays
    with sub-pixel random jitter, then averages the results.

    Gamma correction: apply sqrt() to linearise the colour for a gamma=2
    display (standard sRGB approximation).

    Complexity: O(W * H * S * D) where S = samples, D = max bounce depth.
    """
    pixels = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    for j in tqdm(range(image_height - 1, -1, -1), desc="Rendering"):
        for i in range(image_width):
            color = Vec3(0.0, 0.0, 0.0)

            for _ in range(samples_per_pixel):
                u = (i + random.random()) / (image_width - 1)
                v = (j + random.random()) / (image_height - 1)
                r = camera.get_ray(u, v)
                color = color + ray_color(r, world, max_depth)

            # Average samples
            scale = 1.0 / samples_per_pixel

            # Gamma-correct (gamma = 2 → sqrt)
            r_out = math.sqrt(max(0.0, color.x * scale))
            g_out = math.sqrt(max(0.0, color.y * scale))
            b_out = math.sqrt(max(0.0, color.z * scale))

            # Clamp to [0, 1) and map to [0, 255]
            pixels[image_height - 1 - j, i] = [
                int(256 * max(0.0, min(0.999, r_out))),
                int(256 * max(0.0, min(0.999, g_out))),
                int(256 * max(0.0, min(0.999, b_out))),
            ]

    # ---- Write PPM (plain text, P3) ----
    with open(output_ppm, "w") as f:
        f.write(f"P3\n{image_width} {image_height}\n255\n")
        for row in pixels:
            for pixel in row:
                f.write(f"{int(pixel[0])} {int(pixel[1])} {int(pixel[2])}\n")

    # ---- Write PNG via Pillow ----
    img = Image.fromarray(pixels, "RGB")
    img.save(output_png)

    print(f"Saved: {output_ppm}")
    print(f"Saved: {output_png}")
