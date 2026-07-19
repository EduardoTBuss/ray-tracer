# Ray Tracer 🔭

> A complete recursive ray tracer in Python + NumPy, built from scratch following Peter Shirley's *Ray Tracing in One Weekend* — Lambertian, metal and dielectric (glass) materials, Monte Carlo anti-aliasing, gamma correction, and depth of field.

![Final render](output/final_scene.png)

## Running it

```bash
pip install -r requirements.txt
python scenes/final_scene.py
pytest
```

The final scene takes a few minutes (400×225 px, 100 samples/pixel). For a quick preview, lower `SAMPLES_PER_PIXEL` to 4 and `IMAGE_WIDTH` to 100 in `scenes/final_scene.py`.

## Architecture

### The Hittable interface

Every scene object implements:

```python
def hit(self, ray, t_min: float, t_max: float) -> HitRecord | None:
    ...
```

Concrete objects: `Sphere`, `HittableList`.

### The Material interface

Every material implements:

```python
def scatter(self, ray_in, rec: HitRecord) -> tuple[Ray | None, Vec3 | None]:
    ...
```

Concrete materials: `Lambertian`, `Metal`, `Dielectric`.

## Concepts implemented

| Concept | Where |
|---|---|
| Specular reflection | `vec3.reflect()`, `Metal.scatter()` |
| Refraction (Snell's law) | `vec3.refract()`, `Dielectric.scatter()` |
| Fresnel approximation (Schlick) | `dielectric.reflectance()` |
| Total internal reflection (TIR) | `Dielectric.scatter()` |
| Gamma correction (γ=2) | `render.render()` — `sqrt()` before writing |
| Monte Carlo anti-aliasing | N samples/pixel with random sub-pixel jitter |
| Shadow-acne fix | `T_MIN = 1e-4` on every hit |
| Depth of field | `Camera` — thin-lens model with `aperture` |

## Milestones

- ✅ Milestone 1: Camera + rays + gradient background (PPM)
- ✅ Milestone 2: Spheres with normals as color (debug)
- ✅ Milestone 3: Anti-aliasing (N samples/pixel, Monte Carlo)
- ✅ Milestone 4: Diffuse, metal and dielectric materials — the iconic image

## License

MIT — see [LICENSE](LICENSE).
