"""Shading engine: makes an area look raised (like a filler) by relighting the face in 3D.

Painting highlights and shadows on a photo looks like make-up or dirt, because the paint
ignores where the light in the photo comes from. This engine works like this instead:

1. Surface: MediaPipe gives every landmark a height toward the camera. Interpolated
   between landmarks and smoothed, that is a height map of the face.
2. Light: the photo's own brightness is compared with the surface direction (normal) at
   each skin pixel, and the light that explains it best is found:
       brightness = ambient + diffuse * max(0, normal . light)
   with the light somewhere in front of the face, so the engine knows where the light
   in this photo comes from.
3. Raise: a filter's strokes add a smooth bump to the height map (the filler).
4. Relight: the new normals give a new brightness from the same light. The photo is
   multiplied by  new / old  brightness, in linear light. Where the surface did not
   change the ratio is exactly 1, and because it is a ratio, skin texture and colour
   stay the photo's own.

A stroke can also `fill`: lift skin that is darker than its smoothed surroundings
(a fold or hollow). The landmark surface is too smooth to contain a fold like the
nasolabial line, so the fill works on the photo itself.

A stroke is a soft area drawn from landmarks: a band along a line of points
(closed=False, thickness `width`) or a polygon (closed=True), blurred by `feather`.
Sizes are pixels; the filters turn face-height fractions into pixels.
"""
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

GAMMA = 2.2
RATIO_LIMITS = (0.6, 1.6)      # brightness change can never go past these
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
FIT_SAMPLES = 6000


@dataclass
class Stroke:
    points: np.ndarray                    # (N, 2) pixels
    weights: Optional[np.ndarray] = None  # per point, 0-1 (bands only); None = all 1
    width: float = 0.0                    # band thickness; ignored when closed
    feather: float = 1.0                  # edge softness (Gaussian sigma)
    feather_below: Optional[float] = None  # bands: softness under the line, if different
    lift: float = 0.0                     # height of the raised area toward the camera
    fill: float = 0.0                     # share of a fold/hollow to fill, 0-1
    fill_scales: tuple = (0.0, 0.0)       # (texture blur, surroundings blur) for fill
    shadow: Optional[float] = None        # share of the darkening kept here (None = engine default)
    highlight: float = 1.0                # brightening multiplied by this here
    closed: bool = False


# ---- masks -------------------------------------------------------------------------------

def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), max(sigma, 0.3)) if sigma > 0 else image


def _masked_blur(values, weight, sigma):
    return _blur(values * weight, sigma) / np.maximum(_blur(weight, sigma), 1e-4)


def _dense(points, weights, step):
    """Resample a polyline every `step` px so weights change smoothly along it."""
    out_p, out_w = [points[0]], [weights[0]]
    for (p, wp), (q, wq) in zip(zip(points[:-1], weights[:-1]), zip(points[1:], weights[1:])):
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / step)))
        for t in np.arange(1, n + 1) / n:
            out_p.append(p + (q - p) * t)
            out_w.append(wp + (wq - wp) * t)
    return np.array(out_p), np.array(out_w)


def stroke_mask(stroke, shape, scale=1.0):
    """The stroke's soft mask (0-1, float32) on an image of `shape` = (h, w) at `scale`."""
    mask = np.zeros(shape, np.float32)
    points = np.asarray(stroke.points, np.float64) * scale
    if stroke.closed:
        cv2.fillPoly(mask, [np.round(points * 16).astype(np.int32)], 1.0, cv2.LINE_8, shift=4)
    else:
        weights = np.ones(len(points)) if stroke.weights is None else np.asarray(stroke.weights, np.float64)
        width = max(1.0, stroke.width * scale)
        points, weights = _dense(points, weights, max(1.0, width / 3))
        for p, q, wp, wq in zip(points[:-1], points[1:], weights[:-1], weights[1:]):
            cv2.line(mask, tuple(np.round(p * 16).astype(int)), tuple(np.round(q * 16).astype(int)),
                     float((wp + wq) / 2), max(1, round(width)), cv2.LINE_8, shift=4)
        if stroke.feather_below is not None:
            # Different slope above and below a roughly level band: blend the two blurs
            # across the band's own width, from the upper one to the lower one.
            order = np.argsort(points[:, 0])
            line_y = np.interp(np.arange(shape[1]), points[order, 0], points[order, 1])
            below = np.clip(0.5 + (np.arange(shape[0])[:, None] - line_y[None, :]) / width, 0, 1)
            return (_blur(mask, stroke.feather * scale) * (1 - below)
                    + _blur(mask, stroke.feather_below * scale) * below).astype(np.float32)
    return _blur(mask, stroke.feather * scale)


def stroke_layers(shape, strokes):
    """(lift, fill) maps at full size, each scaled to 0-1, for showing where filters act."""
    lift = np.zeros(shape, np.float32)
    fill = np.zeros(shape, np.float32)
    for stroke in strokes:
        mask = stroke_mask(stroke, shape)
        lift += mask * stroke.lift
        fill += mask * stroke.fill
    return [layer / layer.max() if layer.max() > 0 else layer for layer in (lift, fill)]


# ---- 3D surface and light ---------------------------------------------------------------

def height_map(landmarks, depth, shape, scale, smooth):
    """Face height toward the camera on a grid of `shape`, in grid pixels."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    surface = LinearNDInterpolator(np.asarray(landmarks) * scale, np.asarray(depth) * scale)(xs, ys)
    inside = np.isfinite(surface).astype(np.float32)
    surface = np.nan_to_num(surface).astype(np.float32)
    outside = _masked_blur(surface, inside, max(smooth, 1.0) * 4)   # carry the edge outward
    return _blur(np.where(inside > 0, surface, outside), smooth)


def normals(height):
    """Unit surface normals (x right, y down, z toward the camera)."""
    gy, gx = np.gradient(height)
    n = np.dstack([-gx, -gy, np.ones_like(height)])
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _light_directions(max_angle=70, steps=15, turns=24):
    """Unit vectors on the camera-side half of a sphere (a light can't be behind the face)."""
    out = [np.array([0.0, 0.0, 1.0])]
    for theta in np.radians(np.linspace(max_angle / steps, max_angle, steps)):
        for phi in np.linspace(0, 2 * np.pi, turns, endpoint=False):
            out.append(np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]))
    return np.array(out)


LIGHT_DIRECTIONS = _light_directions()


def fit_light(brightness, n, weight, rng=np.random.default_rng(0)):
    """Find the light that best explains the photo:
        brightness = ambient + diffuse * max(0, normal . light)
    with the light in front of the face and diffuse >= 0, over pixels where weight > 0.5,
    ignoring outliers (hair, shine, moles). Returns (ambient, diffuse, light direction)."""
    rows, cols = np.nonzero(weight > 0.5)
    if len(rows) > FIT_SAMPLES:
        pick = rng.choice(len(rows), FIT_SAMPLES, replace=False)
        rows, cols = rows[pick], cols[pick]
    normal, target = n[rows, cols], brightness[rows, cols]
    keep = np.ones(len(target), bool)
    for _ in range(3):
        lit = np.clip(normal[keep] @ LIGHT_DIRECTIONS.T, 0, None)          # (samples, directions)
        y = target[keep][:, None]
        lit_mean, y_mean = lit.mean(0), y.mean()
        diffuse = ((lit - lit_mean) * (y - y_mean)).sum(0) / np.maximum(((lit - lit_mean) ** 2).sum(0), 1e-9)
        diffuse = np.clip(diffuse, 0, None)
        ambient = y_mean - diffuse * lit_mean
        error = ((y - ambient - diffuse * lit) ** 2).mean(0)
        best = int(np.argmin(error))
        fit = (float(ambient[best]), float(diffuse[best]), LIGHT_DIRECTIONS[best])
        residual = np.abs(target - _shade(fit, normal))
        keep = residual < 3 * 1.4826 * (np.median(residual[keep]) + 1e-6)
    return fit


def _shade(fit, n):
    ambient, diffuse, light = fit
    return ambient + diffuse * np.clip(n @ light, 0, None)


def _to_linear(rgb):
    return ((rgb.astype(np.float32) / 255) ** GAMMA)


def _to_srgb(linear):
    return np.clip(np.clip(linear, 0, None) ** (1 / GAMMA) * 255 + 0.5, 0, 255).astype(np.uint8)


def _relight(crop, strokes, landmarks, depth, region, skin, scale, smooth, shadow):
    ch, cw = crop.shape[:2]
    small = (max(8, round(ch * scale)), max(8, round(cw * scale)))
    bump = np.zeros(small, np.float32)
    # Per-stroke shadow / highlight settings, blended by where each stroke is.
    weight = np.full(small, 1e-3, np.float32)
    keep_dark = np.full(small, 1e-3 * shadow, np.float32)
    boost = np.full(small, 1e-3, np.float32)
    for stroke in strokes:
        mask = stroke_mask(stroke, small, scale)
        bump += mask * stroke.lift * scale
        weight += mask
        keep_dark += mask * (shadow if stroke.shadow is None else stroke.shadow)
        boost += mask * stroke.highlight
    keep_dark /= weight
    boost /= weight

    surface = height_map(landmarks, depth, small, scale, smooth * scale)
    before, after = normals(surface), normals(surface + bump)

    linear = _to_linear(crop)
    brightness = _blur(cv2.resize(linear @ LUMA, small[::-1], interpolation=cv2.INTER_AREA), smooth * scale)
    skin_small = cv2.resize(skin, small[::-1], interpolation=cv2.INTER_AREA)
    coef = fit_light(brightness, before, skin_small)

    old, new = _shade(coef, before), _shade(coef, after)
    floor = 0.05 * max(float(np.median(old[skin_small > 0.5])), 1e-3)
    ratio = np.clip(np.maximum(new, floor) / np.maximum(old, floor), *RATIO_LIMITS).astype(np.float32)
    ratio = np.where(ratio < 1, 1 - (1 - ratio) * keep_dark, 1 + (ratio - 1) * boost)
    ratio = np.clip(ratio, *RATIO_LIMITS)
    ratio = cv2.resize(ratio, (cw, ch), interpolation=cv2.INTER_LINEAR)
    ratio = 1 + (ratio - 1) * region
    return _to_srgb(linear * ratio[..., None])


def _fill(crop, strokes, region, scale):
    ch, cw = crop.shape[:2]
    small = (max(8, round(ch * scale)), max(8, round(cw * scale)))
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    amount = np.zeros(small, np.float32)
    for stroke in strokes:
        amount += stroke_mask(stroke, small, scale) * min(stroke.fill, 1.0)
    weight = cv2.resize(region, small[::-1], interpolation=cv2.INTER_AREA)
    lightness = cv2.resize(lab[..., 0], small[::-1], interpolation=cv2.INTER_AREA)
    texture, surround = max((s.fill_scales for s in strokes), key=lambda s: s[1])
    hollow = np.clip(_masked_blur(lightness, weight, surround * scale)
                     - _masked_blur(lightness, weight, texture * scale), 0, None)
    lift = cv2.resize(np.clip(amount, 0, 1) * weight * hollow, (cw, ch), interpolation=cv2.INTER_LINEAR)
    lab[..., 0] = np.clip(lab[..., 0] + lift, 0, 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)


def apply_shading(image, strokes, landmarks, depth=None, region=None, skin=None, scale=1.0, smooth=2.0,
                  shadow=1.0):
    """Apply strokes to an RGB uint8 image.

    landmarks (468, 2) and depth (468,) describe the face surface (depth is only needed
    for strokes that lift). region: 0-1 map that limits every change (the face).
    skin: 0-1 map of plain skin used to measure the light (defaults to region).
    scale: work at this size (< 1 for big photos). smooth: surface smoothing, pixels.
    shadow: share of the darkening to keep (1 = physical; lower looks cleaner).
    With no strokes the result is an exact copy.
    """
    if not strokes:
        return image.copy()
    h, w = image.shape[:2]
    lm = np.asarray(landmarks, np.float64)
    reach = max(3 * s.feather + s.width for s in strokes) + 2
    x0, y0 = np.maximum(np.floor(lm.min(0) - reach), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(lm.max(0) + reach) + 1, [w, h]).astype(int)
    origin = np.array([x0, y0], np.float64)
    local = [replace(s, points=np.asarray(s.points, np.float64) - origin) for s in strokes]

    full = np.ones((h, w), np.float32)
    region = (full if region is None else region.astype(np.float32))[y0:y1, x0:x1]
    skin = region if skin is None else skin.astype(np.float32)[y0:y1, x0:x1]
    result = image[y0:y1, x0:x1]

    lifting = [s for s in local if s.lift]
    if lifting:
        if depth is None:
            raise ValueError("Raising an area needs each landmark's depth (points(..., depth=True)).")
        result = _relight(result, lifting, lm - origin, depth, region, skin, scale, smooth, shadow)
    filling = [s for s in local if s.fill > 0]
    if filling:
        result = _fill(result, filling, region, scale)

    out = image.copy()
    out[y0:y1, x0:x1] = result
    return out
