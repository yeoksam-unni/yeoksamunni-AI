"""Nose filters: F8 alar (nose wing) narrowing and tip slim (shape), F8 nose bridge (3D relight).

Same layout as jaw.py: *_POINTS or lines, a tuning dict and *_UI per filter.
"""
import numpy as np

from engines.shading import Stroke
from .common import inward, shape_handles
from .face_frame import face_frame

# ---- F8 alar narrowing (shape): 콧볼 보톡스 -----------------------------------------------
ALAR_POINTS = {129: 1.0, 64: 0.9, 98: 0.8, 102: 0.7, 48: 0.6,
               358: 1.0, 294: 0.9, 327: 0.8, 331: 0.7, 278: 0.6}
ALAR_ANCHORS = [1, 4, 2, 6, 195, 0]   # nose tip, bridge, nose base, upper lip
ALAR = {"per_step": 0.0012, "sigma": 0.035, "anchor_sigma": 0.03}
ALAR_UI = {"label": "F8 콧볼 축소", "max": 10, "step": 0.1}


def alar_narrow(landmarks, strength):
    return shape_handles(landmarks, strength, ALAR, ALAR_POINTS, inward, ALAR_ANCHORS)


# ---- F8 nose tip slim (shape): 코방울 narrower, for 코조각주사 ---------------------------
# The rounded tip (lobule) sits between the bridge end (4) and the nostrils. Its sides
# (220/440 upper, 237/457 lower) move toward the middle; the tip centre and the nose
# wings stay, so only the bulb gets slimmer, not the nostrils (that is F8 콧볼 축소,
# 콧볼 보톡스).
TIP_POINTS = {220: 1.0, 237: 1.0, 45: 0.6, 44: 0.6, 241: 0.4,
              440: 1.0, 457: 1.0, 275: 0.6, 274: 0.6, 461: 0.4}
TIP_ANCHORS = [1, 4, 5, 19, 2,               # tip centre line
               115, 218, 64, 344, 438, 294]  # nose wings
TIP = {"per_step": 0.0008, "sigma": 0.02, "anchor_sigma": 0.012}
TIP_UI = {"label": "F8 코끝 슬림 (코방울)", "max": 10, "step": 0.1}


def tip_slim(landmarks, strength):
    return shape_handles(landmarks, strength, TIP, TIP_POINTS, inward, TIP_ANCHORS)


# ---- F8 nose bridge (shading engine, 3D relight) -----------------------------------
# A ridge is raised along the bridge and relit with the photo's own light: the top of
# the bridge catches the light and the sides turn away from it, like a higher nose.
BRIDGE_LINE = [168, 6, 197, 195, 5, 4]            # between the eyes -> just above the tip
BRIDGE_WEIGHTS = np.array([0.4, 0.9, 1.0, 1.0, 0.9, 0.5])
BRIDGE = {
    "lift_per_step": 0.004,    # ridge height per slider step (face height)
    "width": 0.02,             # ridge width
    "feather": 0.012,          # how gently the ridge slopes into the sides
}
BRIDGE_UI = {"label": "F8 콧대 (볼륨)", "max": 10, "step": 0.1}


def nose_bridge(landmarks, strength):
    lm = np.asarray(landmarks, np.float64)
    h = face_frame(lm).height
    t = BRIDGE
    return [Stroke(lm[BRIDGE_LINE], BRIDGE_WEIGHTS, width=t["width"] * h, feather=t["feather"] * h,
                   lift=strength * t["lift_per_step"] * h)]


FILTERS = {
    "F8_alar": {"engine": "shape", "fn": alar_narrow, "tuning": ALAR, "ui": ALAR_UI},
    "F8_tip": {"engine": "shape", "fn": tip_slim, "tuning": TIP, "ui": TIP_UI},
    "F8_bridge": {"engine": "shade", "fn": nose_bridge, "tuning": BRIDGE, "ui": BRIDGE_UI},
}
