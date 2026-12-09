"""Volume filters (shading engine, 3D relight): F5 filler volume for 이마, 앞볼, 팔자, 턱끝.

Each filter raises a soft area of the 3D face surface toward the camera and relights it
with the photo's own light (see engines/shading.py), so it looks like a filler.

Per filter:
- *_AREAS: landmark polygons (one per side), or *_LINES for bands along a line
- tuning dict: lift_per_step (height per slider step), feather, ... as fractions of
  face height
- *_UI: slider label, maximum and step size
"""
import numpy as np

from engines.shading import Stroke
from .face_frame import face_frame


def _areas(landmarks, strength, areas, tuning):
    lm = np.asarray(landmarks, np.float64)
    h = face_frame(lm).height
    return [Stroke(lm[area], closed=True, feather=tuning["feather"] * h,
                   lift=strength * tuning["lift_per_step"] * h)
            for area in areas]


# ---- 이마 (forehead): one broad dome --------------------------------------------------
# Top row (hairline side) left -> right, then the row above the brows right -> left.
FOREHEAD_AREAS = [[103, 67, 109, 10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104]]
FOREHEAD = {"lift_per_step": 0.007, "feather": 0.04}
FOREHEAD_UI = {"label": "F5 이마", "max": 10, "step": 0.1}


def forehead_volume(landmarks, strength):
    return _areas(landmarks, strength, FOREHEAD_AREAS, FOREHEAD)


# ---- 앞볼 (front cheek, apple of the cheek) ---------------------------------------------
FRONT_CHEEK_AREAS = [
    [117, 118, 119, 100, 36, 205, 187, 123],
    [346, 347, 348, 329, 266, 425, 411, 352],
]
FRONT_CHEEK = {"lift_per_step": 0.007, "feather": 0.035}
FRONT_CHEEK_UI = {"label": "F5 앞볼", "max": 10, "step": 0.1}


def front_cheek_volume(landmarks, strength):
    return _areas(landmarks, strength, FRONT_CHEEK_AREAS, FRONT_CHEEK)


# ---- 팔자 (nasolabial fold) ---------------------------------------------------------------
# The fold is a dark line in the photo that the smooth landmark surface does not have,
# so this one mostly fills (lifts the fold toward its surroundings) and lifts a little.
NASOLABIAL_LINES = [[142, 203, 206, 216], [371, 423, 426, 436]]   # nose side -> mouth corner
NASOLABIAL_WEIGHTS = np.array([0.5, 1.0, 1.0, 0.6])
NASOLABIAL = {
    "fill_per_step": 0.1,     # share of the fold filled per step (10 -> 100%)
    "lift_per_step": 0.002,
    "width": 0.02,
    "feather": 0.015,
    "texture": 0.008,         # blur that ignores pores when measuring the fold
    "surround": 0.04,         # how far around the fold counts as "surroundings"
}
NASOLABIAL_UI = {"label": "F5 팔자", "max": 10, "step": 0.1}


def nasolabial_volume(landmarks, strength):
    lm = np.asarray(landmarks, np.float64)
    h = face_frame(lm).height
    t = NASOLABIAL
    return [Stroke(lm[line], NASOLABIAL_WEIGHTS, width=t["width"] * h, feather=t["feather"] * h,
                   lift=strength * t["lift_per_step"] * h, fill=strength * t["fill_per_step"],
                   fill_scales=(t["texture"] * h, t["surround"] * h))
            for line in NASOLABIAL_LINES]


# ---- 턱끝 (chin) ----------------------------------------------------------------------------
CHIN_AREAS = [[201, 200, 421, 428, 396, 175, 171, 208]]
CHIN = {"lift_per_step": 0.007, "feather": 0.03}
CHIN_UI = {"label": "F5 턱끝 (볼륨)", "max": 10, "step": 0.1}


def chin_volume(landmarks, strength):
    return _areas(landmarks, strength, CHIN_AREAS, CHIN)


FILTERS = {
    "F5_forehead": {"engine": "shade", "fn": forehead_volume, "tuning": FOREHEAD, "ui": FOREHEAD_UI},
    "F5_front_cheek": {"engine": "shade", "fn": front_cheek_volume, "tuning": FRONT_CHEEK, "ui": FRONT_CHEEK_UI},
    "F5_nasolabial": {"engine": "shade", "fn": nasolabial_volume, "tuning": NASOLABIAL, "ui": NASOLABIAL_UI},
    "F5_chin": {"engine": "shade", "fn": chin_volume, "tuning": CHIN, "ui": CHIN_UI},
}
