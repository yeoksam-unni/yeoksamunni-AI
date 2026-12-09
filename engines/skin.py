"""Skin engine: texture edits that keep the skin's own tone and fine grain.

The photo is split by size (frequency separation) and only the layer a filter is about
is changed:

    finest grain  (< ~0.15% of face height)   kept, so skin never looks plastic
    pores         (~0.2-0.6%)                 F10 pore blur
    marks, lines  (~0.6-2%)                   F9 wrinkles, F11 scars, F15 tone   [later]
    tone, shape   (larger)                    F14 redness                        [later]

The smooth base comes from a guided (edge-preserving) filter of the skin's own
lightness: on flat skin it is the local average, so the result takes the person's own
skin tone; at a real edge (nostril, lip, brow) it keeps the edge instead of smearing it.

All edits are blended by a 0-1 mask (a brush stroke, or a face area) times strength.
Work happens only inside the mask's bounding box, so a small brush stays fast.
"""
import cv2
import numpy as np


def _box(image, radius):
    size = 2 * max(1, int(round(radius))) + 1
    return cv2.boxFilter(image, -1, (size, size), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide, source, radius, eps):
    """Edge-preserving smoothing of `source`, edges taken from `guide` (He et al. 2010).

    Where the guide varies less than sqrt(eps) inside the window the result is the
    local average; where it varies more (an edge) the result follows the guide.
    """
    mean_g, mean_s = _box(guide, radius), _box(source, radius)
    cov = _box(guide * source, radius) - mean_g * mean_s
    var = _box(guide * guide, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return _box(a, radius) * guide + _box(b, radius)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), max(sigma, 0.3))


def _bounds(mask, pad, shape):
    rows, cols = np.nonzero(mask > 1e-3)
    if not len(rows):
        return None
    h, w = shape
    return (max(0, rows.min() - pad), min(h, rows.max() + pad + 1),
            max(0, cols.min() - pad), min(w, cols.max() + pad + 1))


def _to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def _to_rgb(lab):
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)


def lift_lines(image, mask, amount, width, smooth, ridge, limit=None):
    """Fade thin dark lines (wrinkles) inside mask, keeping pores and grain.

    A morphological closing with a disk wider than the lines gives the skin as it would
    look without them; closing - lightness is how deep each line is. That depth is
    blurred by `smooth` (px) and added back, so the correction itself is smooth and the
    skin's fine texture stays. `ridge` (0-1) also lowers the thin bright edge that
    runs beside a fold. width: widest line to remove (px). amount: 0-1.
    limit: if given, lines up to this depth (Lab L) are lifted fully and deeper dark
    things (nostril rims, stray hair, the face edge) fade out by twice this.
    """
    weight = np.clip(mask * amount, 0, 1).astype(np.float32)
    box = _bounds(weight, int(2 * width + 3 * smooth) + 2, image.shape[:2])
    if box is None or amount <= 0:
        return image.copy()
    y0, y1, x0, x1 = box
    crop = image[y0:y1, x0:x1]
    lab = _to_lab(crop)
    lightness = lab[..., 0]
    size = 2 * max(1, int(round(width))) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    depth = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, disk) - lightness       # dark lines
    edge = lightness - cv2.morphologyEx(lightness, cv2.MORPH_OPEN, disk)          # bright edges
    depth = _blur(depth, smooth)
    if limit:
        depth = depth * np.clip(2 - depth / limit, 0, 1)
    change = depth - ridge * _blur(edge, smooth)
    lab[..., 0] = np.clip(lightness + change * weight[y0:y1, x0:x1], 0, 100)
    out = image.copy()
    out[y0:y1, x0:x1] = _to_rgb(lab)
    return out


def smooth_texture(image, mask, amount, radius, grain, grain_keep, eps, colour):
    """Smooth skin texture at the `radius` scale inside mask.

    image: RGB uint8. mask: 0-1 float, same size. amount: 0-1 (1 = fully smoothed).
    radius: size of what gets smoothed (px). grain: blur that separates the detail
    that is kept (px); grain_keep: share of that detail put back (keeps the skin real).
    A small grain keeps only the finest grain (pore blur); a grain near pore size keeps
    the pores too, so only larger bumps and marks are evened (scars).
    eps: edge threshold in Lab L units squared. colour: share applied to colour (a, b)
    as well, which evens colour specks and marks.
    """
    weight = np.clip(mask * amount, 0, 1).astype(np.float32)
    box = _bounds(weight, int(3 * radius + 3 * grain) + 2, image.shape[:2])
    if box is None or amount <= 0:
        return image.copy()
    y0, y1, x0, x1 = box
    crop = image[y0:y1, x0:x1]
    w = weight[y0:y1, x0:x1, None]

    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lightness = lab[..., 0]
    target = np.empty_like(lab)
    for c in range(3):
        channel = lab[..., c]
        base = guided_filter(lightness, channel, radius, eps)
        fine = channel - _blur(channel, grain)
        target[..., c] = base + fine * grain_keep
    change = target - lab
    change[..., 1:] *= colour
    lab = lab + change * w

    out = image.copy()
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    out[y0:y1, x0:x1] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def _masked_blur(image, weight, sigma):
    """Blur of image using only pixels where weight > 0, so background and hair stay out."""
    weight = weight.astype(np.float32)
    total = np.maximum(_blur(weight, sigma), 1e-4)
    if image.ndim == 3:
        weight, total = weight[..., None], total[..., None]
    return _blur(image * weight, sigma) / total


def calm_redness(image, mask, amount, sigma, reference, start):
    """Lower redness (Lab a*) where the skin is redder than the person's own usual skin.

    The usual redness is the `reference` percentile of a* over the mask, so the result
    keeps the person's skin tone and only red patches (cheeks, nose wings) calm down.
    Redness is measured on a blur of `sigma` px (patches, not single pixels); excess
    below `start` (a* units) is left alone so normal variation stays. amount: 0-1.
    """
    weight = np.clip(mask, 0, 1).astype(np.float32)
    box = _bounds(weight, int(3 * sigma) + 2, image.shape[:2])
    if box is None or amount <= 0:
        return image.copy()
    y0, y1, x0, x1 = box
    lab = _to_lab(image[y0:y1, x0:x1])
    w = weight[y0:y1, x0:x1]
    red = lab[..., 1]
    usual = np.percentile(red[w > 0.5], reference) if np.any(w > 0.5) else np.median(red)
    patch = _masked_blur(red, w, sigma)
    excess = np.maximum(patch - usual - start, 0)
    lab[..., 1] = red - excess * (amount * w)
    out = image.copy()
    out[y0:y1, x0:x1] = _to_rgb(lab)
    return out


def even_tone(image, mask, amount, small, large, limit, colour):
    """Even out blotchy skin tone: dark and brownish patches move toward the skin around them.

    Patches are what a `small` px blur shows against a `large` px blur of the skin. The
    large scale holds the face's shape and light (cheekbones, jaw shadow), which stays;
    only the band between is evened. Dark patches up to `limit` L units are lifted fully,
    deeper ones (nostrils, folds) fade out so real features stay. colour: share of the
    yellow/brown (b*) and red (a*) excess removed too. amount: 0-1.
    """
    weight = np.clip(mask, 0, 1).astype(np.float32)
    box = _bounds(weight, int(3 * large) + 2, image.shape[:2])
    if box is None or amount <= 0:
        return image.copy()
    y0, y1, x0, x1 = box
    lab = _to_lab(image[y0:y1, x0:x1])
    w = weight[y0:y1, x0:x1]
    patch = _masked_blur(lab, w, small)
    around = _masked_blur(lab, w, large)
    band = patch - around
    dark = np.maximum(-band[..., 0], 0)
    keep = np.clip(2 - dark / limit, 0, 1)            # 1 up to limit, 0 at 2 x limit
    lab[..., 0] += dark * keep * amount * w
    for channel in (1, 2):                             # brownish/yellow patches: a*, b* above their surroundings
        extra = np.maximum(band[..., channel], 0) * keep
        lab[..., channel] -= extra * colour * amount * w
    out = image.copy()
    out[y0:y1, x0:x1] = _to_rgb(lab)
    return out


def add_glow(image, mask, landmarks, depth, amount, sheen, shine, sheen_power, shine_power,
             scale, smooth, edge, base):
    """Dewy glow: light reflecting off the face where its surface faces the photo's own light.

    The face surface comes from the landmark depths, the light direction is fitted to the
    photo (as in the shading engine), and the reflection is Blinn-Phong toward the camera:
    a broad sheen (power sheen_power) plus a tighter shine (shine_power), so the glow sits
    on the forehead, nose bridge, cheekbones and chin as it would under that light. It is
    added as light (a screen blend in linear light), so it never clips and the skin's
    colour and texture show through. amount: 0-1. scale: work size for the surface (< 1
    for speed). smooth: surface smoothing, px. edge: the glow fades out over this many px
    inside the face outline (the rim faces sideways, and the surface there is a guess).
    base: blur (px) of the skin the glow is measured against, so it lies smooth over
    lines and pores instead of tracing them.
    """
    from engines.shading import LUMA, _to_linear, _to_srgb, fit_light, height_map, normals

    weight = np.clip(mask, 0, 1).astype(np.float32)
    box = _bounds(weight, 2, image.shape[:2])
    if box is None or amount <= 0:
        return image.copy()
    y0, y1, x0, x1 = box
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    small = (max(8, round(ch * scale)), max(8, round(cw * scale)))
    lm = np.asarray(landmarks, np.float64) - [x0, y0]
    n = normals(height_map(lm, depth, small, scale, smooth * scale))
    linear = _to_linear(crop)
    brightness = _blur(cv2.resize(linear @ LUMA, small[::-1], interpolation=cv2.INTER_AREA), smooth * scale)
    skin = cv2.resize(weight[y0:y1, x0:x1], small[::-1], interpolation=cv2.INTER_AREA)
    light = fit_light(brightness, n, skin)[2]
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    facing = np.clip(n @ half, 0, 1).astype(np.float32)
    reflect = sheen * facing ** sheen_power + shine * facing ** shine_power
    reflect = cv2.resize(reflect, (cw, ch), interpolation=cv2.INTER_LINEAR)
    local = weight[y0:y1, x0:x1]
    size = 2 * max(1, int(round(edge))) + 1
    inner = cv2.erode((local > 0.5).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    inner = _blur(inner, edge / 2) * local
    reflect = np.clip(reflect * amount * inner, 0, 1)[..., None]
    room = 1 - _blur(np.clip(linear, 0, 1), base)                     # screen with white light ...
    out = image.copy()
    out[y0:y1, x0:x1] = _to_srgb(linear + room * reflect)              # ... over the smoothed skin
    return out
