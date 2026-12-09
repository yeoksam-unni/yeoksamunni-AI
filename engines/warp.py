"""Shape engine: move landmark handles and bend the photo to match.

1. Handles: landmarks to move (with a target displacement) and anchors (displacement 0).
2. Displacement field: each pixel takes a Gaussian-weighted average of nearby handle
   moves (never more than the largest move, so no overshoot or ripples), then anchors
   scale it down to zero around themselves. Far-away pixels (background) do not move.
3. Backward mapping: output pixel q takes its colour from the source at q - field(q).
   The field is built at the handles' destination positions.
"""
from dataclasses import dataclass, field as dataclass_field

import cv2
import numpy as np


@dataclass
class WarpHandles:
    """What one or more shape filters ask for, in pixels."""
    moves: dict = dataclass_field(default_factory=dict)   # landmark index -> np.array([dx, dy])
    sigmas: dict = dataclass_field(default_factory=dict)  # landmark index -> spread (px), moves and anchors
    anchors: set = dataclass_field(default_factory=set)   # landmark indices kept fixed


def merge_handles(handles_list):
    """Combine several filters.

    Displacements on the same landmark add up and keep the widest spread. Anchors keep the
    tightest spread. A landmark any filter moves is no longer an anchor.
    """
    merged = WarpHandles()
    anchor_sigmas = {}
    for handles in handles_list:
        for index, move in handles.moves.items():
            merged.moves[index] = merged.moves.get(index, 0) + np.asarray(move, float)
            merged.sigmas[index] = max(merged.sigmas.get(index, 0.0), handles.sigmas[index])
        for index in handles.anchors:
            if index in handles.sigmas:
                anchor_sigmas[index] = min(anchor_sigmas.get(index, np.inf), handles.sigmas[index])
        merged.anchors |= handles.anchors
    merged.anchors -= set(merged.moves)
    for index in merged.anchors:
        if index in anchor_sigmas:
            merged.sigmas[index] = anchor_sigmas[index]
    return merged


def _gaussians(points, centers, sigmas):
    r2 = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    return np.exp(-r2 / (2 * sigmas[None, :] ** 2))


def displacement_field(moved, shifts, moved_sigmas, anchors, anchor_sigmas, shape, step=None):
    """Bounded blend of handle moves -> (H, W, 2) float32 per-pixel displacement.

    field(p) = sum_i g_i(p) * shift_i / max(1, sum_i g_i(p))   (a weighted average, so it
               never exceeds the largest requested shift and cannot ring)
             * prod_j (1 - a_j(p))                             (zero at every anchor)
    """
    h, w = shape
    moved = np.asarray(moved, np.float64).reshape(-1, 2)
    shifts = np.asarray(shifts, np.float64).reshape(-1, 2)
    anchors = np.asarray(anchors, np.float64).reshape(-1, 2)
    if len(moved) == 0 or not np.any(shifts):
        return np.zeros((h, w, 2), np.float32)

    # The field is smooth, so evaluate it on a coarse grid (<= ~256 px on the long side)
    # and upsample; this keeps memory flat for 12 MP phone photos.
    if step is None:
        step = max(2, int(np.ceil(max(h, w) / 256)))
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    grid = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float64)

    g = _gaussians(grid, moved, np.asarray(moved_sigmas, np.float64))
    coarse = (g @ shifts) / np.maximum(g.sum(1), 1.0)[:, None]
    if len(anchors):
        a = _gaussians(grid, anchors, np.asarray(anchor_sigmas, np.float64))
        coarse *= np.prod(1.0 - a, axis=1)[:, None]
    coarse = coarse.reshape(*ys.shape, 2).astype(np.float32)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)


def moved_landmarks(landmarks, field, iterations=5):
    """Where each landmark ends up after remap(image, field).

    remap reads the output pixel p from p - field(p), so a landmark l lands on the p
    with p = l + field(p); a few fixed-point steps find it.
    """
    lm = np.asarray(landmarks, np.float64)
    moved = lm.copy()
    for _ in range(iterations):
        xy = moved.astype(np.float32).reshape(1, -1, 2)
        shift = cv2.remap(field, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        moved = lm + shift.reshape(-1, 2)
    return moved


def remap(image, field):
    """Backward mapping. A zero field returns the image unchanged."""
    h, w = image.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, xs - field[..., 0], ys - field[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def apply_warp(image, landmarks, handles, anchor_sigma):
    """Bend `image` so each moved landmark heads to landmark + move.

    landmarks: (468, 2) pixel array. anchor_sigma: spread (px) for anchors the filter
    did not give a spread to.
    Returns (warped image, displacement field). Use the same field to warp the region
    mask so clicks still hit the right part after editing.
    """
    lm = np.asarray(landmarks, np.float64)
    moved = sorted(handles.moves)
    anchors = sorted(handles.anchors - set(moved))
    if not moved:
        return image.copy(), np.zeros((*image.shape[:2], 2), np.float32)

    shifts = np.array([handles.moves[i] for i in moved], np.float64)
    field = displacement_field(
        lm[moved] + shifts, shifts, [handles.sigmas[i] for i in moved],
        lm[anchors], [handles.sigmas.get(i, anchor_sigma) for i in anchors],
        image.shape[:2])
    return remap(image, field), field
