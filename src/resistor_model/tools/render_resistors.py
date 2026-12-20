"""Generate train-only labeled RGB images of parametric 3-D axial resistors.

Orthographic ray casting of a surface of revolution. The same intersections
drive shading, band IDs and polygons. Distances are in body half-lengths.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from resistor_model.constants import BAND_COLORS
from resistor_model.decoder import TEMPCO, TOLERANCE, _decode_one

PAINT = dict(
    zip(
        BAND_COLORS,
        [
            (28, 26, 30),
            (111, 55, 33),
            (202, 32, 32),
            (240, 108, 27),
            (244, 208, 38),
            (31, 135, 72),
            (34, 79, 160),
            (129, 58, 140),
            (118, 118, 122),
            (235, 231, 220),
            (189, 145, 67),
            (177, 178, 175),
        ],
    )
)
# Fitted to median stripe RGB in the aligned and rres training partitions.
# Values here are before lighting. Silver has no reliable real reference.
PHONE_PAINT = {
    "black": (31, 35, 38),
    "brown": (90, 58, 48),
    "red": (165, 59, 61),
    "orange": (207, 114, 52),
    "yellow": (203, 189, 60),
    "green": (39, 121, 67),
    "blue": (34, 96, 155),
    "violet": (89, 73, 124),
    "gray": (126, 134, 139),
    "white": (229, 239, 251),
    "gold": (156, 124, 66),
    "silver": PAINT["silver"],
}
BODIES = [
    (221, 186, 139),
    (199, 157, 111),
    (229, 218, 180),
    (73, 165, 211),
    (90, 193, 205),
    (103, 134, 180),
    (122, 161, 120),
    (169, 148, 137),
]
BACKGROUNDS = ("paper", "wood", "board", "fabric")


@dataclass(frozen=True)
class Part:
    colors: tuple[str, ...]
    edges: tuple[tuple[float, float], ...]
    body: tuple[int, int, int]
    radius: float
    waist: float
    lead_radius: float

    def profile(self):
        # Shoulders, cylindrical film and flared end caps.
        x = np.array([0, 0.48, 0.57, 0.64, 0.72, 0.81, 0.88, 0.94, 0.978, 1.0])
        r = np.array(
            [
                self.waist,
                self.waist,
                self.waist + 0.01,
                (1 + self.waist) / 2,
                0.992,
                1,
                0.982,
                0.9,
                0.71,
                0.34,
            ]
        )
        return np.r_[-x[:0:-1], x], self.radius * np.r_[r[:0:-1], r]


def sample_part(rng, colors=None, body=None, radius=None):
    if colors is None:
        count = int(rng.choice([3, 4, 5, 6], p=[0.1, 0.38, 0.32, 0.2]))
        digits = [int(rng.integers(1, 10)), int(rng.integers(10))]
        if count >= 5:
            digits.append(int(rng.integers(10)))
        if rng.random() < 0.28:
            i = int(rng.integers(1, len(digits)))
            digits[i] = digits[i - 1]
        colors = [BAND_COLORS[i] for i in digits]
        colors.append(str(rng.choice(BAND_COLORS[:8] + ["gold", "silver"])))
        if count > 3:
            common = ["gold", "gold", "silver"] if count == 4 else ["brown", "red"]
            colors.append(str(rng.choice(common if rng.random() < 0.7 else list(TOLERANCE))))
        if count == 6:
            colors.append(str(rng.choice(list(TEMPCO))))
    if not _decode_one(list(colors)).valid or colors[0] == "black":
        raise ValueError("expected a valid 3-6 band code in electrical order")
    n = len(colors)
    widths = rng.uniform(0.066, min(0.155, 0.72 / n), n)
    gaps = rng.uniform(0.65, 1.35, n - 1)
    if n > 3:
        gaps[2 if n == 4 else 3] *= rng.uniform(1.05, 2.45)
    if rng.random() < 0.38:
        gaps[int(rng.integers(n - 1))] = rng.uniform(0.09, 0.25)
    start, stop = rng.uniform(-0.83, -0.65), rng.uniform(0.61, 0.83)
    gaps *= (stop - start - widths.sum()) / gaps.sum()
    left = start + np.r_[0, np.cumsum(widths[:-1] + gaps)]
    body = body if body is not None else BODIES[int(rng.integers(len(BODIES)))]
    return Part(
        tuple(colors),
        tuple(zip(left, left + widths)),
        tuple(body),
        radius if radius is not None else rng.uniform(0.245, 0.405),
        rng.uniform(0.72, 0.99),
        rng.uniform(0.035, 0.066),
    )


def _background(rng, kind, size):
    h, w = size
    y, x = np.indices(size, dtype=np.float32)
    if kind == "wood":
        base = rng.uniform(0.5, 1.15) * np.array([174, 114, 75])
        grain = cv2.resize(rng.normal(size=(h // 2, 6)), (w, h), interpolation=cv2.INTER_CUBIC)
        texture = grain * 10 + 7 * np.sin(0.39 * y + 2 * np.sin(x * 0.021) + grain * 0.4)
    elif kind == "board":
        base = np.array([[31, 93, 65], [28, 71, 107], [55, 55, 58]])[rng.integers(3)]
        texture = np.zeros(size, np.float32)
        for _ in range(24):
            a, b = int(rng.integers(w)), int(rng.integers(h))
            dx, dy = int(rng.integers(-80, 80)), int(rng.integers(-50, 50))
            cv2.polylines(
                texture,
                [np.array([[a, b], [a + dx, b], [a + dx + dy, b + dy]], np.int32)],
                False,
                26.0,
                int(rng.integers(1, 5)),
            )
            cv2.circle(texture, (a, b), int(rng.integers(3, 9)), 108.0, -1)
            cv2.circle(texture, (a, b), 2, -30.0, -1)
    elif kind == "fabric":
        base = rng.uniform(30, 165, 3)
        texture = 9 * (np.sin(x * 2.7 + 0.25 * y) + np.sin(y * 2.9 - 0.25 * x))
    else:
        base = rng.uniform(164, 246) + rng.uniform(-12, 12, 3)
        texture = rng.normal(0, 3, size)
    bg = (base + texture[..., None]).clip(0, 255).astype(np.float32)
    return cv2.GaussianBlur(bg, (7, 7), rng.uniform(0.4, 2.3))


def _surface(part, u, v, tilt):
    """First ray hit, in local (axial, transverse, depth) coordinates."""
    xp, rp = part.profile()
    c, s = np.cos(tilt), np.sin(tilt)

    # Orthographic projection u = x*cos(tilt) - z*sin(tilt).
    def inside(z):
        x = (u + z * s) / c
        r = np.interp(x, xp, rp, left=0, right=0)
        return (np.abs(x) <= 1) & (v * v + z * z <= r * r)

    # Bracket the frontmost intersection (including the oblique far cap).
    zmax = np.sqrt(np.maximum(part.radius**2 - v * v, 0))
    hit = np.zeros_like(u, dtype=bool)
    near = zmax.copy()
    far = -zmax
    for fraction in np.linspace(1.0, -1.0, 9):
        z = fraction * zmax
        found = ~hit & inside(z)
        far = np.where(found, z, far)
        near = np.where(found, z + 0.25 * zmax, near)
        hit |= found
    for _ in range(8):
        mid = (near + far) * 0.5
        ok = inside(mid)
        far, near = np.where(ok, mid, far), np.where(ok, near, mid)
    x = (u + far * s) / c
    slope = np.diff(rp) / np.diff(xp)
    nx = -np.interp(x, (xp[1:] + xp[:-1]) * 0.5, slope)
    nx = np.where(np.abs(x) > 0.999, np.sign(x) * 100, nx)
    r = np.maximum(np.hypot(v, far), 1e-6)
    normal = np.stack((nx, v / r, far / r), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return hit, x, normal


def _bounds(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = cv2.convexHull(np.vstack(contours))
    x, y, w, h = cv2.boundingRect(points)
    return {"bbox": [x, y, x + w, y + h], "polygon": points[:, 0].tolist()}


def render(
    part,
    rng,
    *,
    size=(240, 384),
    angle=None,
    background=None,
    damage=None,
    exposure=None,
    tilt=None,
    scale=None,
    phone=False,
):
    h, w = size
    angle = rng.uniform(-180, 180) if angle is None else angle
    tilt = rng.uniform(-10, 10) if tilt is None else tilt
    damage = rng.choice([0.0, rng.uniform(0.1, 1.0)]) if damage is None else damage
    exposure = rng.uniform(-0.85, 0.75) if exposure is None else exposure
    background = str(rng.choice(BACKGROUNDS)) if background is None else background
    scale = rng.uniform(0.62, 0.94) if scale is None else scale
    a, t = np.deg2rad([angle, tilt])
    ca, sa = np.cos(a), np.sin(a)
    r = part.radius
    length = 1 + r * abs(np.sin(t))
    half = 0.5 * scale * min(w / (abs(ca) * length + abs(sa) * r), h / (abs(sa) * length + abs(ca) * r))
    y, x = np.indices(size, dtype=np.float32)
    x, y = (x - w / 2) / half, (y - h / 2) / half
    u, v = ca * x + sa * y, -sa * x + ca * y
    # Limit the surface solve to rays that intersect the bounding volume.
    region = (np.abs(u) <= length) & (np.abs(v) <= r)
    visible, axial, normal = _surface(part, u[region], v[region], t)
    body = np.zeros(size, bool)
    body[region] = visible
    axial, normal = axial[visible], normal[visible]
    transverse = v[body]
    ids = np.zeros(size, np.uint8)
    ids[body] = 1
    ring = np.ones(len(axial), np.uint8)
    palette = PHONE_PAINT if phone else PAINT
    paint = [part.body, part.body] + [palette[c] for c in part.colors]
    for i, (start, end) in enumerate(part.edges):
        ring[(axial >= start) & (axial <= end)] = 2 + i
    ids[body] = ring
    metal = np.array([False, False] + [c in ("silver", "gold") for c in part.colors])[ring]
    albedo = (np.array(paint) * rng.uniform(0.91, 1.09, (len(paint), 3)))[ring]
    # Surface wear: chips and thin diagonal scratches, with a dark scorch halo.
    if damage:
        for _ in range(1 + int(9 * damage)):
            dx, dy = axial - rng.uniform(-0.85, 0.85), transverse - rng.uniform(-0.7 * r, 0.7 * r)
            d = ((dx + dy * rng.uniform(-1, 1)) / rng.uniform(0.004, 0.035)) ** 2 + (
                dy / rng.uniform(0.012, 0.13)
            ) ** 2
            chip = d < rng.uniform(0.5, 1.5, len(d))
            albedo[chip] = rng.choice([48, 203]) * np.array([1.0, 0.88, 0.71])
        d = ((axial - rng.uniform(-0.9, 0.9)) / 0.18) ** 2 + ((transverse - rng.uniform(-r, r)) / 0.16) ** 2
        albedo *= 1 - 0.77 * damage * np.exp(-d[:, None])
    light = np.array([rng.uniform(-0.65, 0.65), rng.uniform(-1.0, 1.0), rng.uniform(0.45, 1.0)])
    light /= np.linalg.norm(light)
    halfway = light + [np.sin(t), 0, np.cos(t)]
    halfway /= np.linalg.norm(halfway)
    diffuse = 0.24 + 0.86 * np.maximum(normal @ light, 0)
    highlight = np.maximum(normal @ halfway, 0) ** np.where(metal, 24.0, rng.uniform(45, 205))
    gloss = np.where(metal, 0.76, rng.uniform(0.055, 0.54))
    radiance = (albedo / 255.0) ** 2.2 * diffuse[:, None] + (highlight * gloss)[:, None]
    radiance[metal] *= rng.uniform(0.69, 1.21, (int(metal.sum()), 1))

    bend = np.where(u < 0, rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65))
    dist = (v - bend * np.maximum(np.abs(u) - 1.0, 0) ** 2) / part.lead_radius
    leads = (np.abs(dist) < 1) & ~body & (np.abs(u) > 0.87)
    wire = 73 + 91 * np.sqrt(1 - dist[leads] ** 2) + 99 * np.exp(-(((dist[leads] + 0.32) / 0.19) ** 2))
    shadow = (body | leads).astype(np.float32)
    dx, dy = -half * r * 0.6 * np.array([ca * light[0] - sa * light[1], sa * light[0] + ca * light[1]])
    shadow = cv2.warpAffine(shadow, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]]), (w, h))
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, half * r * 0.22))
    rgb = _background(rng, background, size) * (1 - 0.54 * shadow[..., None])
    rgb[leads] = wire[:, None] * [0.96, 0.98, 1.0]
    rgb[body] = 255 * radiance ** (1 / 2.2)
    warm = rng.uniform(-0.14, 0.14)
    rgb *= (2 ** (exposure / 2.2)) * np.array([1 + warm, rng.uniform(0.96, 1.04), 1 - warm])
    rgb = cv2.GaussianBlur(rgb, (9, 9), rng.uniform(0.42, 1.35))
    rgb += rng.normal(0, rng.uniform(1.0, 5.0), rgb.shape)
    if phone:
        # Simulate lens softness and the loss of detail when digital zoom
        # resizes a small sensor crop. Preserve projected label coordinates.
        ratio = rng.uniform(0.35, 1.0)
        rgb = cv2.resize(cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA), (w, h))
    image = np.clip(rgb, 0, 255).astype(np.uint8)
    ann = {
        **_bounds(body),
        "body_annotation_type": "polygon",
        "first_band_index": 0,
        "bands": [{"color": color, **_bounds(ids == i + 2)} for i, color in enumerate(part.colors)],
    }
    scene = {
        "phone": phone,
        "angle": angle,
        "tilt": tilt,
        "scale": scale,
        "exposure_ev": exposure,
        "damage": damage,
        "background": background,
        "light": light.tolist(),
        "part": asdict(part),
    }
    return image, ids, ann, scene


def export_mesh(part: Part, path: Path, rings=64):
    """Portable GLB of the same lathe profile with separate paint materials."""
    import trimesh

    scene = trimesh.Scene()
    xp, rp = part.profile()
    theta = np.arange(rings) * 2 * np.pi / rings

    def add(name, xs, radii, color, metal=False):
        vertices = np.stack(
            [
                np.broadcast_to(np.array(xs)[:, None], (len(xs), rings)),
                np.outer(radii, np.cos(theta)),
                np.outer(radii, np.sin(theta)),
            ],
            axis=-1,
        ).reshape(-1, 3)
        idx = np.arange(len(vertices)).reshape(-1, rings)
        nxt = np.roll(idx, -1, axis=1)
        faces = np.vstack(
            [
                np.stack([idx[:-1], nxt[:-1], idx[1:]], -1).reshape(-1, 3),
                np.stack([idx[1:], nxt[:-1], nxt[1:]], -1).reshape(-1, 3),
            ]
        )
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        material = trimesh.visual.material.PBRMaterial(
            name=name,
            baseColorFactor=[*color, 255],
            metallicFactor=0.85 if metal else 0.04,
            roughnessFactor=0.32 if metal else 0.49,
        )
        mesh.visual = trimesh.visual.TextureVisuals(material=material)
        scene.add_geometry(mesh, geom_name=name, node_name=name)

    # Close the shell with radial shoulders into straight leads.
    add("body", np.r_[-1.0, xp, 1.0], np.r_[part.lead_radius, rp, part.lead_radius], part.body)
    for i, (color, (left, right)) in enumerate(zip(part.colors, part.edges)):
        xs = np.r_[left, xp[(xp > left) & (xp < right)], right]
        add(f"{i + 1}_{color}", xs, np.interp(xs, xp, rp) + 0.001, PAINT[color], color in {"gold", "silver"})
    for sign, name in ((-1, "left_lead"), (1, "right_lead")):
        xs = np.sort(np.array([1.0, 2.45]) * sign)
        add(name, xs, [part.lead_radius] * 2, (190, 188, 184), True)
    scene.export(str(path))


def generate(
    root: Path, count: int, seed: int, *, mesh=False, colors=None, body=None, radius=None, **options
):
    if count < 1 or seed < 0:
        raise ValueError("positive count and nonnegative seed required")
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError(f"choose a new or empty output folder: {root}")
    # Refuse to replace an existing dataset or mix incompatible parameter sets.
    with (root / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for i in range(count):
            rng = np.random.default_rng([seed, i])
            part = sample_part(rng, colors, body, radius)
            if mesh and i == 0:
                export_mesh(part, root / "part.glb")
            rgb, ids, ann, scene = render(part, rng, **options)
            key = f"synthetic-{seed}-{i:07d}"
            ann["id"] = key
            row = {
                "image": key + ".jpg",
                "mask": key + ".png",
                "session_id": key,
                "split": "train",
                "resistors": [ann],
                "render": dict(seed=seed, index=i, **scene),
            }
            if not cv2.imwrite(
                str(root / row["image"]),
                rgb[..., ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 98))],
            ):
                raise OSError(row["image"])
            if not cv2.imwrite(str(root / row["mask"]), ids):
                raise OSError(row["mask"])
            manifest.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phone", action="store_true", help="use measured stripe palette and digital zoom")
    parser.add_argument("--mesh", action="store_true", help="also export the first 3-D part as GLB")
    parser.add_argument("--colors", type=lambda s: s.split(","), help="comma-separated, electrical order")
    parser.add_argument("--body", type=lambda s: tuple(bytes.fromhex(s)), help="RGB hex, e.g. 57AACC")
    parser.add_argument("--radius", type=float, help="diameter / length, 0.2 to 0.45")
    parser.add_argument("--angle", type=float, help="in-plane angle in degrees")
    parser.add_argument("--tilt", type=float, help="out-of-plane degrees, -12 to 12")
    parser.add_argument("--scale", type=float, help="fraction of frame, 0.5 to 0.95")
    parser.add_argument("--exposure", type=float, help="EV")
    parser.add_argument("--background", choices=BACKGROUNDS)
    parser.add_argument("--damage", type=float, help="wear intensity from 0 to 1")
    args = vars(parser.parse_args())
    for name, lo, hi in [
        ("radius", 0.2, 0.45),
        ("tilt", -12, 12),
        ("scale", 0.5, 0.95),
        ("damage", 0, 1),
        ("exposure", -2, 2),
    ]:
        if args[name] is not None and not lo <= args[name] <= hi:
            parser.error(f"{name} must be in [{lo}, {hi}]")
    if args["body"] is not None and len(args["body"]) != 3:
        parser.error("body must be a six-digit RGB hex value")
    cv2.setNumThreads(1)
    generate(args.pop("output"), **args)


if __name__ == "__main__":
    main()
