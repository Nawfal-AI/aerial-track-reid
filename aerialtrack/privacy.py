"""Privacy by design: geocaged airspace and real time blurring.

Two separate ideas, both implemented as plain functions so they can be tested and reused:

  Geocage        a flight volume (polygon in metres plus a maximum altitude). The planner asks whether a
                 position or a waypoint is inside it and how close it is to the boundary.
  PrivacyFilter  decides which pixels or which people are blurred in the video, given the property polygon
                 in the image. The polygon in the image is obtained by projecting the property outline with
                 the drone pose (see geometry3d.project_polygon_to_image).

The system must not do face recognition. Blurring is applied before anything is stored or streamed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .geometry3d import Camera, project


# ----------------------------------------------------------------------------- polygons
def point_in_polygon(pt: Sequence[float], poly: np.ndarray) -> bool:
    """Even odd rule. poly is (N, 2)."""
    x, y = float(pt[0]), float(pt[1])
    poly = np.asarray(poly, dtype=np.float64)
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi:
            inside = not inside
        j = i
    return inside


def distance_to_polygon_boundary(pt: Sequence[float], poly: np.ndarray) -> float:
    p = np.asarray(pt, dtype=np.float64)
    poly = np.asarray(poly, dtype=np.float64)
    best = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def polygon_mask(shape_hw, poly: np.ndarray) -> np.ndarray:
    import cv2

    m = np.zeros(shape_hw[:2], dtype=np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    return m.astype(bool)


# ----------------------------------------------------------------------------- geocage
@dataclass
class Geocage:
    polygon_enu: np.ndarray        # (N, 2) metres
    max_altitude_m: float = 60.0
    min_altitude_m: float = 2.0
    margin_m: float = 2.0          # keep this far inside the boundary

    def contains(self, position_enu: Sequence[float]) -> bool:
        x, y, z = position_enu
        return point_in_polygon((x, y), self.polygon_enu) and self.min_altitude_m <= z <= self.max_altitude_m

    def margin_to_boundary(self, position_enu: Sequence[float]) -> float:
        """Positive inside, negative outside, in metres (horizontal)."""
        d = distance_to_polygon_boundary(position_enu[:2], self.polygon_enu)
        return d if point_in_polygon(position_enu[:2], self.polygon_enu) else -d

    def waypoint_allowed(self, position_enu: Sequence[float]) -> bool:
        return self.contains(position_enu) and self.margin_to_boundary(position_enu) >= self.margin_m

    def path_allowed(self, a: Sequence[float], b: Sequence[float], step_m: float = 1.0) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(int(np.ceil(np.linalg.norm(b - a) / step_m)), 1)
        return all(self.waypoint_allowed(a + (b - a) * k / n) for k in range(n + 1))


def project_polygon_to_image(cam: Camera, R_wc: np.ndarray, t: np.ndarray, poly_enu_xy: np.ndarray, ground_z: float = 0.0) -> Optional[np.ndarray]:
    """Property outline on the ground to image coordinates. Returns None if any vertex is behind the camera
    (a full implementation would clip the polygon against the image plane)."""
    pts = np.column_stack([np.asarray(poly_enu_xy, float), np.full(len(poly_enu_xy), ground_z)])
    uv, depth = project(cam, R_wc, t, pts)
    if np.any(depth <= 0):
        return None
    return uv


# ----------------------------------------------------------------------------- blurring
def pixelate(img: np.ndarray, mask: np.ndarray, block: int = 16) -> np.ndarray:
    """Replace every block by its mean colour inside the mask. Pixelation cannot be undone, unlike a light blur."""
    out = img.copy()
    H, W = img.shape[:2]
    for y in range(0, H, block):
        for x in range(0, W, block):
            m = mask[y : y + block, x : x + block]
            if not m.any():
                continue
            patch = img[y : y + block, x : x + block]
            mean = patch[m].mean(axis=0)
            patch_out = out[y : y + block, x : x + block]
            patch_out[m] = mean.astype(img.dtype)
    return out


def gaussian_region_blur(img: np.ndarray, mask: np.ndarray, ksize: int = 31) -> np.ndarray:
    import cv2

    k = ksize | 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    out = img.copy()
    out[mask] = blurred[mask]
    return out


class PrivacyFilter:
    """mode:
       outside          blur every pixel outside the property polygon (neighbours and public space)
       persons_outside  blur only people whose foot point is outside the polygon
       persons_all      blur all people (for streams that go to a third party)
    """

    def __init__(self, polygon_img: Optional[np.ndarray], mode: str = "persons_outside", method: str = "pixelate", block: int = 16, person_classes: Sequence[int] = (0, 1)):
        if mode not in ("outside", "persons_outside", "persons_all"):
            raise ValueError(mode)
        if mode != "persons_all" and polygon_img is None:
            raise ValueError("a polygon is required for this mode")
        self.poly, self.mode, self.method, self.block = polygon_img, mode, method, block
        self.person_classes = set(int(c) for c in person_classes)

    def _apply(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return pixelate(img, mask, self.block) if self.method == "pixelate" else gaussian_region_blur(img, mask, self.block * 2 + 1)

    def apply(self, frame: np.ndarray, boxes_xyxy: Optional[np.ndarray] = None, classes: Optional[np.ndarray] = None) -> np.ndarray:
        H, W = frame.shape[:2]
        if self.mode == "outside":
            return self._apply(frame, ~polygon_mask((H, W), self.poly))
        mask = np.zeros((H, W), dtype=bool)
        if boxes_xyxy is not None:
            for b, c in zip(np.asarray(boxes_xyxy).reshape(-1, 4), classes if classes is not None else np.zeros(len(boxes_xyxy))):
                if int(c) not in self.person_classes:
                    continue
                foot = ((b[0] + b[2]) / 2.0, b[3])
                if self.mode == "persons_all" or not point_in_polygon(foot, self.poly):
                    x1, y1, x2, y2 = [int(round(v)) for v in b]
                    mask[max(y1, 0) : min(y2, H), max(x1, 0) : min(x2, W)] = True
        return self._apply(frame, mask) if mask.any() else frame.copy()
