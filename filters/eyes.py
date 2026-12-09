"""Eye filters (shading engine, 3D relight): F16 aegyo-sal.

Aegyo-sal is the small roll of fullness right under the lower lashes. A thin roll is
raised on the 3D surface there and relit with the photo's own light, so its top
catches the light and its lower edge turns into a soft crease by itself.
Strongest in the middle of the eye and fading toward both corners.

Landmark rows under each eye, outer corner -> inner corner:
  LID    lower lid line
  BELOW  the row just under it (bottom of the aegyo-sal)
"""
import numpy as np

from engines.shading import Stroke
from .common import between
from .face_frame import face_frame

EYES = [  # (LID, BELOW, next row down) per eye
    ([7, 163, 144, 145, 153, 154, 155], [25, 110, 24, 23, 22, 26, 112], [31, 228, 229, 230, 231, 232, 233]),
    ([249, 390, 373, 374, 380, 381, 382], [255, 339, 254, 253, 252, 256, 341], [261, 448, 449, 450, 451, 452, 453]),
]
WEIGHTS = np.array([0.3, 0.7, 1.0, 1.0, 1.0, 0.7, 0.3])   # outer -> inner corner

AEGYO = {
    "lift_per_step": 0.005,   # roll height per slider step (face height)
    "band_pos": 0.75,         # roll centre: share of the way from the lid line to BELOW
    "width": 0.02,            # roll thickness
    "feather": 0.018,         # softness above the roll centre: long slope = wide highlight
    "feather_below": 0.006,   # softness below it: short slope = narrow crease
    "shadow": 0.25,           # share of the darkening kept (lower = lighter crease)
    "highlight": 2.2,         # brightening on the lit side multiplied by this
}
AEGYO_UI = {"label": "F16 애교살", "max": 10, "step": 0.1}


def aegyo_sal(landmarks, strength):
    h = face_frame(landmarks).height
    t = AEGYO
    return [Stroke(between(landmarks, lid, below, t["band_pos"]), WEIGHTS,
                   width=t["width"] * h, feather=t["feather"] * h, feather_below=t["feather_below"] * h,
                   lift=strength * t["lift_per_step"] * h,
                   shadow=t["shadow"], highlight=t["highlight"])
            for lid, below, _ in EYES]


FILTERS = {
    "F16_aegyo_sal": {"engine": "shade", "fn": aegyo_sal, "tuning": AEGYO, "ui": AEGYO_UI},
}
