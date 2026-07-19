"""
hittable_list.py — A scene container that forwards hit queries to every object
and returns the closest intersection.
"""


class HittableList:
    """
    Ordered list of hittable objects.
    hit() iterates all objects and returns the record with the smallest t.

    Complexity: O(n) per query — acceptable for scenes with few objects.
    For production use, replace with a BVH (Bounding Volume Hierarchy).
    """

    def __init__(self, objects=None):
        self.objects = objects or []

    def add(self, obj) -> None:
        """Append an object to the scene."""
        self.objects.append(obj)

    def clear(self) -> None:
        """Remove all objects."""
        self.objects.clear()

    def hit(self, ray, t_min: float, t_max: float):
        """
        Return the HitRecord of the closest intersection in [t_min, t_max],
        or None if the ray misses everything.
        """
        closest = t_max
        hit_anything = None

        for obj in self.objects:
            rec = obj.hit(ray, t_min, closest)
            if rec is not None:
                closest = rec.t
                hit_anything = rec

        return hit_anything
