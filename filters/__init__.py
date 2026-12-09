"""Filter registry.

Each filter module (jaw, cheek, temple, volume, lips, nose, eyes, skin) lists its filters in FILTERS:
    {"F1_jaw_lift": {"engine": "shape", "fn": jaw_lift, "tuning": JAW_LIFT, "ui": JAW_LIFT_UI}, ...}
engine is "shape" (fn returns WarpHandles), "shade" (fn returns a list of Strokes) or
"skin" (fn(image, landmarks, strength, mask) returns the edited image); it defaults to
"shape". A skin filter with "brush": True works only where the user painted (masks).
Add a filter by writing it in the matching module and adding it to that module's
FILTERS. Sliders are ordered by filter number.

apply_filters always runs shape, then shading, then skin, each on the result of the
one before with the landmarks (and brush masks) moved along, so the order the user
picked filters in does not matter.
"""
import re

import cv2
import numpy as np

from engines.shading import apply_shading
from engines.warp import apply_warp, merge_handles, moved_landmarks, remap
from . import cheek, eyes, jaw, lips, nose, skin, temple, volume
from .face_frame import face_frame

_ALL = {**jaw.FILTERS, **cheek.FILTERS, **temple.FILTERS, **volume.FILTERS,
        **lips.FILTERS, **nose.FILTERS, **skin.FILTERS, **eyes.FILTERS}


# F5 has one filter per area; they are listed in this order (the rest by number).
F5_AREAS = ["F5_forehead", "F5_temple", "F5_front_cheek", "F5_side_cheek",
            "F5_nasolabial", "F5_chin", "F5_chin_length"]


def _slider_order(name):
    """F1_jaw_lift -> (1, 0), F5_temple -> (5, 1), F16_aegyo_sal -> (16, 0)."""
    number = int(re.match(r"F(\d+)_", name).group(1))
    return number, F5_AREAS.index(name) if name in F5_AREAS else 0


_ALL = dict(sorted(_ALL.items(), key=lambda item: _slider_order(item[0])))

FILTERS = {name: spec["fn"] for name, spec in _ALL.items()}          # in slider order
ENGINE_OF = {name: spec.get("engine", "shape") for name, spec in _ALL.items()}
WARP_FILTERS = {n: fn for n, fn in FILTERS.items() if ENGINE_OF[n] == "shape"}
SHADE_FILTERS = {n: fn for n, fn in FILTERS.items() if ENGINE_OF[n] == "shade"}
SKIN_FILTERS = {n: fn for n, fn in FILTERS.items() if ENGINE_OF[n] == "skin"}
BRUSH_FILTERS = [n for n, spec in _ALL.items() if spec.get("brush")]
DEPTH_FILTERS = {n for n, spec in _ALL.items() if spec.get("depth")}   # skin filters that need depth
UI = {name: spec["ui"] for name, spec in _ALL.items()}

# Shared engine settings (fractions of face height).
ENGINE = {
    "anchor_sigma": 0.06,     # shape: spread of fixed points a filter did not size itself
    "face_edge": 0.015,       # shade: how softly changes fade out at the face outline
    "surface_smooth": 0.025,  # shade: smoothing of the 3D surface before lighting
    "shadow": 0.6,            # shade: share of the darkening side kept (1 = physical)
    "eye_guard": 0.004,       # shade: margin around the eye opening that never changes (lashes)
    "skin_guard": 0.004,      # skin: margin around eyes, brows and lips that skin filters skip
}
SHADE_WORK_HEIGHT = 500       # shading works with the face about this many px tall

# Tuning values the filter lab exposes as sliders. Each dict is read at call time,
# so changing a value here (or in the lab) changes the next render.
TUNING = {"engine": ENGINE, **{name: spec["tuning"] for name, spec in _ALL.items()}}

# Not plain skin: left out when measuring the photo's light.
FEATURES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],        # eye
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],     # eye
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],                                           # brow
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],                                   # brow
    [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],  # lips
    [98, 97, 2, 326, 327, 294, 278, 344, 440, 275, 4, 45, 220, 115, 48, 64],             # nostrils, tip
]


def warp_handles(landmarks, edits):
    """Merged shape-engine handles for the shape filters in `edits`."""
    return merge_handles(WARP_FILTERS[f](landmarks, s) for f, s in edits.items() if s and f in WARP_FILTERS)


def shade_strokes(landmarks, edits):
    """All shading strokes for the shading filters in `edits`."""
    return [stroke for f, s in edits.items() if s and f in SHADE_FILTERS
            for stroke in SHADE_FILTERS[f](landmarks, s)]


def face_region(landmarks, shape):
    """0-1 map of the face (landmark hull), faded at the edge. Limits all shading."""
    height = face_frame(landmarks).height
    hull = cv2.convexHull(np.round(np.asarray(landmarks) * 16).astype(np.int32))
    region = np.zeros(shape, np.float32)
    cv2.fillConvexPoly(region, hull, 1.0, cv2.LINE_8, shift=4)
    edge = ENGINE["face_edge"] * height
    region = cv2.erode(region, np.ones((3, 3), np.uint8), iterations=max(1, round(edge)))
    return cv2.GaussianBlur(region, (0, 0), max(edge, 0.5))


def skin_region(landmarks, shape, region=None):
    """face_region without eyes, brows, lips and nostrils: where the light is measured."""
    height = face_frame(landmarks).height
    skin = (face_region(landmarks, shape) if region is None else region).copy()
    features = np.zeros(shape, np.uint8)
    for polygon in FEATURES:
        cv2.fillPoly(features, [np.round(np.asarray(landmarks)[polygon]).astype(np.int32)], 1)
    grow = max(1, round(0.015 * height))
    features = cv2.dilate(features, np.ones((3, 3), np.uint8), iterations=grow)
    skin[features > 0] = 0
    return skin


def eye_guard(landmarks, shape):
    """0-1 map of the eye openings plus the lash line, faded: shading leaves it alone."""
    height = face_frame(landmarks).height
    guard = np.zeros(shape, np.uint8)
    for polygon in FEATURES[:2]:
        cv2.fillPoly(guard, [np.round(np.asarray(landmarks)[polygon]).astype(np.int32)], 1)
    margin = ENGINE["eye_guard"] * height
    guard = cv2.dilate(guard, np.ones((3, 3), np.uint8), iterations=max(1, round(margin)))
    return cv2.GaussianBlur(guard.astype(np.float32), (0, 0), max(margin, 0.5))


def skin_area(landmarks, shape):
    """0-1 map where skin filters may act: the face without eyes, brows and lips."""
    height = face_frame(landmarks).height
    guard = np.zeros(shape, np.uint8)
    for polygon in FEATURES[:5]:
        cv2.fillPoly(guard, [np.round(np.asarray(landmarks)[polygon]).astype(np.int32)], 1)
    margin = ENGINE["skin_guard"] * height
    guard = cv2.dilate(guard, np.ones((3, 3), np.uint8), iterations=max(1, round(margin)))
    guard = cv2.GaussianBlur(guard.astype(np.float32), (0, 0), max(margin, 0.5))
    return face_region(landmarks, shape) * (1 - guard)


def apply_filters(image, landmarks, edits, depth=None, masks=None):
    """Apply all edits ({filter id: strength}) to an RGB image.

    depth: each landmark's height toward the camera (points(..., depth=True)); needed
    by the shading filters. masks: {brush filter id: 0-1 float mask in the original
    photo's pixels} for brush filters (a brush filter without a mask does nothing).
    Shape filters are merged and bent in one pass, so stacking filters does not blur
    the photo repeatedly; shading and then skin follow on the bent photo.
    Returns (edited image, displacement field, landmarks after the bend).
    """
    unknown = set(edits) - set(FILTERS)
    if unknown:
        raise KeyError(f"Unknown filters: {sorted(unknown)}")
    height = face_frame(landmarks).height
    edited, field = apply_warp(image, landmarks, warp_handles(landmarks, edits),
                               ENGINE["anchor_sigma"] * height)
    moved = moved_landmarks(landmarks, field)
    strokes = shade_strokes(moved, edits)
    if strokes:
        region = face_region(moved, image.shape[:2]) * (1 - eye_guard(moved, image.shape[:2]))
        edited = apply_shading(edited, strokes, moved, depth, region, skin_region(moved, image.shape[:2], region),
                               scale=min(1.0, SHADE_WORK_HEIGHT / height),
                               smooth=ENGINE["surface_smooth"] * height, shadow=ENGINE["shadow"])
    skin_edits = [(f, s) for f, s in edits.items() if s and f in SKIN_FILTERS]
    if skin_edits:
        area = skin_area(moved, image.shape[:2])
        for f, s in skin_edits:
            if f in BRUSH_FILTERS:
                painted = (masks or {}).get(f)
                if painted is None or not np.any(painted):
                    continue
                mask = remap(np.asarray(painted, np.float32), field) * area   # follows the bend
            else:
                mask = area
            if f in DEPTH_FILTERS:
                if depth is None:
                    continue   # needs each landmark's depth (points(..., depth=True))
                edited = SKIN_FILTERS[f](edited, moved, s, mask, depth=depth)
            else:
                edited = SKIN_FILTERS[f](edited, moved, s, mask)
    return edited, field, moved
