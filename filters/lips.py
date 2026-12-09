"""Lip filters (shape engine): F6 lip volume, F6 lip width, F7 mouth-corner lift.

Same layout as jaw.py: *_POINTS, a tuning dict and *_UI per filter.
"""
from .common import outward, shape_handles

UPPER_OUTER = {0: 1.0, 37: 0.95, 267: 0.95, 39: 0.8, 269: 0.8, 40: 0.55, 270: 0.55, 185: 0.3, 409: 0.3}
LOWER_OUTER = {17: 1.0, 84: 0.95, 314: 0.95, 181: 0.8, 405: 0.8, 91: 0.55, 321: 0.55, 146: 0.3, 375: 0.3}
INNER_CENTER = [13, 14, 82, 312, 87, 317]
NOSE_BASE = 2
CHIN = 152

# ---- F6 lip volume: outer lip line out, inner line kept (upper lift also shortens the philtrum)
LIP_VOLUME_POINTS = {**UPPER_OUTER, **LOWER_OUTER}
LIP_VOLUME_ANCHORS = INNER_CENTER + [61, 291, NOSE_BASE, CHIN]
LIP_VOLUME = {"per_step": 0.0015, "upper": 1.0, "lower": 1.0, "sigma": 0.04, "anchor_sigma": 0.03}
LIP_VOLUME_UI = {"label": "F6 입술 볼륨", "max": 10, "step": 0.1}


def lip_volume(landmarks, strength):
    def direction(lm, frame, index):
        return frame.up if index in UPPER_OUTER else -frame.up
    handles = shape_handles(landmarks, strength, LIP_VOLUME, LIP_VOLUME_POINTS, direction, LIP_VOLUME_ANCHORS)
    # upper/lower set the balance between the two lips (directions are normalised above)
    for index in handles.moves:
        handles.moves[index] = handles.moves[index] * (
            LIP_VOLUME["upper"] if index in UPPER_OUTER else LIP_VOLUME["lower"])
    return handles


# ---- F6 lip width: corners out -------------------------------------------------------
LIP_WIDTH_POINTS = {61: 1.0, 291: 1.0, 78: 0.7, 308: 0.7, 146: 0.5, 375: 0.5, 185: 0.5, 409: 0.5}
LIP_WIDTH_ANCHORS = [0, 17, 13, 14, NOSE_BASE, CHIN]
LIP_WIDTH = {"per_step": 0.002, "sigma": 0.05, "anchor_sigma": 0.04}
LIP_WIDTH_UI = {"label": "F6 입술 가로", "max": 10, "step": 0.1}


def lip_width(landmarks, strength):
    return shape_handles(landmarks, strength, LIP_WIDTH, LIP_WIDTH_POINTS, outward, LIP_WIDTH_ANCHORS)


# ---- F7 mouth-corner lift ------------------------------------------------------------
CORNER_POINTS = {61: 1.0, 291: 1.0, 78: 0.8, 308: 0.8, 146: 0.5, 375: 0.5, 185: 0.3, 409: 0.3}
CORNER_ANCHORS = [0, 17, 13, 14, NOSE_BASE, CHIN]
CORNER_LIFT = {"per_step": 0.0012, "outward": 0.2, "sigma": 0.04, "anchor_sigma": 0.04}
CORNER_LIFT_UI = {"label": "F7 입꼬리 올리기", "max": 10, "step": 0.1}


def corner_lift(landmarks, strength):
    def direction(lm, frame, index):
        return frame.up + frame.outward(lm[index]) * CORNER_LIFT["outward"]
    return shape_handles(landmarks, strength, CORNER_LIFT, CORNER_POINTS, direction, CORNER_ANCHORS)


FILTERS = {
    "F6_lip_volume": {"fn": lip_volume, "tuning": LIP_VOLUME, "ui": LIP_VOLUME_UI},
    "F6_lip_width": {"fn": lip_width, "tuning": LIP_WIDTH, "ui": LIP_WIDTH_UI},
    "F7_corner_lift": {"fn": corner_lift, "tuning": CORNER_LIFT, "ui": CORNER_LIFT_UI},
}
