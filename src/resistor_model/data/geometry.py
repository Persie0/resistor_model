from __future__ import annotations

import cv2
import numpy as np


def _band_centers(bands: list[dict]) -> np.ndarray:
    return np.asarray([[(b["bbox"][0] + b["bbox"][2]) * 0.5, (b["bbox"][1] + b["bbox"][3]) * 0.5] for b in bands], dtype=np.float32)


def _canonical_unit(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float32)
    norm = max(float(np.linalg.norm(u)), 1e-8)
    u = u / norm
    if abs(float(u[0])) >= abs(float(u[1])):
        if u[0] < 0:
            u = -u
    elif u[1] < 0:
        u = -u
    return u


def axis_unit(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return _canonical_unit(vt[0])


def polygon_axis_unit(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 3:
        return axis_unit(points)
    if len(points) > 3 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    rect = cv2.minAreaRect(points)
    box = cv2.boxPoints(rect)
    edges = np.roll(box, -1, axis=0) - box
    lengths = np.linalg.norm(edges, axis=1)
    return _canonical_unit(edges[int(np.argmax(lengths))])


def estimate_axis_angle(points: np.ndarray) -> float:
    u = axis_unit(points)
    return float(np.degrees(np.arctan2(u[1], u[0])))


def estimate_polygon_axis_angle(points: np.ndarray) -> float:
    u = polygon_axis_unit(points)
    return float(np.degrees(np.arctan2(u[1], u[0])))


def _corners(bbox: list[float] | tuple[float, ...]) -> np.ndarray:
    x1, y1, x2, y2 = map(float, bbox)
    return np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def _project_bounds(h: np.ndarray, points: np.ndarray) -> list[float]:
    pts = cv2.perspectiveTransform(points[None, :, :], h)[0]
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def _box_axis(bbox: list[float] | tuple[float, ...]) -> np.ndarray:
    x1, y1, x2, y2 = map(float, bbox)
    return np.array([1.0, 0.0], dtype=np.float32) if (x2 - x1) >= (y2 - y1) else np.array([0.0, 1.0], dtype=np.float32)


def rectify_resistor(
    image: np.ndarray,
    bands: list[dict],
    resistor_bbox: list[float] | tuple[float, ...] | None = None,
    resistor_polygon: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
    output_size: tuple[int, int] = (128, 768),
    longitudinal_margin: float = 0.30,
    transverse_margin: float = 1.2,
    jitter: dict[str, float] | None = None,
    projected_body: list[float] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    if not bands:
        raise ValueError("at least one band is required")
    out_h, out_w = output_size
    centers = _band_centers(bands)

    body_points = None
    if resistor_polygon is not None:
        body_points = np.asarray(resistor_polygon, dtype=np.float32).reshape(-1, 2)
        u = polygon_axis_unit(body_points)
        origin = body_points.mean(axis=0)
    elif resistor_bbox is not None:
        body_points = _corners(resistor_bbox)
        u = _box_axis(resistor_bbox)
        origin = body_points.mean(axis=0)
    else:
        u = axis_unit(centers)
        origin = centers.mean(axis=0)

    v = np.array([-u[1], u[0]], dtype=np.float32)
    pts = body_points if body_points is not None else np.concatenate([_corners(b["bbox"]) for b in bands], axis=0)
    rel = pts - origin
    pu, pv = rel @ u, rel @ v
    min_u, max_u = float(pu.min()), float(pu.max())
    min_v, max_v = float(pv.min()), float(pv.max())

    band_widths_u, band_heights_v = [], []
    for b in bands:
        bp = _corners(b["bbox"]) - origin
        bu, bv = bp @ u, bp @ v
        band_widths_u.append(float(bu.max() - bu.min()))
        band_heights_v.append(float(bv.max() - bv.min()))

    if body_points is None:
        span_u = max(max_u - min_u, np.median(band_widths_u) * 4.0, 1.0)
        body_half = max((max_v - min_v) * 0.5, float(np.median(band_heights_v)) * transverse_margin)
        min_u -= span_u * longitudinal_margin
        max_u += span_u * longitudinal_margin
        min_v, max_v = -body_half, body_half
    else:
        pad_u = max(1.0, 0.05 * (max_u - min_u))
        pad_v = max(1.0, 0.08 * (max_v - min_v))
        min_u -= pad_u
        max_u += pad_u
        min_v -= pad_v
        max_v += pad_v

    if jitter:
        angle = float(jitter.get("angle", 0.0))
        if angle:
            cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
            u = np.array([u[0] * cos_a - u[1] * sin_a, u[0] * sin_a + u[1] * cos_a], dtype=np.float32)
            v = np.array([-u[1], u[0]], dtype=np.float32)
        span_u_w, span_v_w = max_u - min_u, max_v - min_v
        cen_u = 0.5 * (min_u + max_u) + float(jitter.get("shift_u", 0.0)) * span_u_w
        cen_u += float(jitter.get("source_shift_px", 0.0))
        cen_v = 0.5 * (min_v + max_v) + float(jitter.get("shift_v", 0.0)) * span_v_w
        half_u = 0.5 * span_u_w * float(jitter.get("scale_u", 1.0))
        half_v = 0.5 * span_v_w * float(jitter.get("scale_v", 1.0))
        min_u, max_u = cen_u - half_u, cen_u + half_u
        min_v, max_v = cen_v - half_v, cen_v + half_v

    src = np.asarray([
        origin + u * min_u + v * min_v,
        origin + u * max_u + v * min_v,
        origin + u * max_u + v * max_v,
        origin + u * min_u + v * max_v,
    ], dtype=np.float32)
    dst = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    h = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image, h, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if projected_body is not None and body_points is not None:
        projected_body[:] = _project_bounds(h, body_points)
    transformed = []
    for band in bands:
        # Project the ring silhouette directly. A diagonal axis-aligned box
        # grows by up to a body diameter when rotated back to horizontal.
        polygon = band.get("polygon")
        points = np.asarray(polygon, np.float32) if polygon is not None else _corners(band["bbox"])
        transformed.append({"color": band["color"], "bbox": _project_bounds(h, points)})
    return crop, transformed
