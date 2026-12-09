"""Temple filter (shape engine): F5 관자 (temple) filler.

Same idea as F5 뒷볼 (side cheek, cheek.py): the face outline above the cheekbone dips in at
the temples, so those outline points move outward while the cheekbone and the upper
forehead stay fixed.

Face outline from the top of the forehead down the side:
  10 -> 109/338 -> 67/297 -> 103/332 -> 54/284 -> 21/251 -> 162/389 -> 127/356 -> 234/454
The temple is around 21/251, 162/389 and 127/356.
"""
from .common import outward, shape_handles

TEMPLE_POINTS = {21: 0.7, 162: 1.0, 127: 0.8,
                 251: 0.7, 389: 1.0, 356: 0.8}
TEMPLE_ANCHORS = [54, 284,      # upper forehead corner
                  234, 454,     # cheekbone, ear level
                  70, 300,      # eyebrow tail: keep the brow in place
                  33, 263]      # outer eye corners
TEMPLE = {
    "per_step": 0.002,     # 슬라이더 한 칸 마다 바뀌는 값의 크기
    "sigma": 0.07,
    "anchor_sigma": 0.04,
}
TEMPLE_UI = {"label": "F5 관자", "max": 10, "step": 0.1}


def temple_fill(landmarks, strength):
    return shape_handles(landmarks, strength, TEMPLE, TEMPLE_POINTS, outward, TEMPLE_ANCHORS)


FILTERS = {
    "F5_temple": {"engine": "shape", "fn": temple_fill, "tuning": TEMPLE, "ui": TEMPLE_UI},
}
