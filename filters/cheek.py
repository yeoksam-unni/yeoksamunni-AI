"""Cheek filter (shape engine): F5 뒷볼 (side cheek) volume. The other F5 areas: volume.py, temple.py, jaw.py.

Same layout as jaw.py: *_POINTS, a tuning dict and *_UI.

F5 뒷볼: the face outline from top is 234/454 (cheekbone, ear level) -> 93/323 ->
132/361 -> 58/288 -> 172/397 (jaw angle). A peanut face dips in between the cheekbone
and the jaw angle, so the points in between move outward while both ends stay fixed.
"""
from .common import outward, shape_handles

# ---- F5 뒷볼 side-cheek volume (shape) ---------------------------------------------------
SIDE_CHEEK_POINTS = {93: 0.8, 132: 1.0, 58: 0.6,
                     323: 0.8, 361: 1.0, 288: 0.6}
SIDE_CHEEK_ANCHORS = [234, 454,            # cheekbone: keep its width
                      172, 397,            # jaw angle: keep the jaw as it is
                      61, 291, 0, 17, 1,   # mouth and nose
                      33, 263]             # outer eye corners
SIDE_CHEEK = {
    "per_step": 0.002,     # 슬라이더 한 칸 마다 바뀌는 값의 크기
    "sigma": 0.08,         # spread of the fill
    "anchor_sigma": 0.04,  # small so the fixed ends stay close to the filled part
}
SIDE_CHEEK_UI = {"label": "F5 뒷볼", "max": 10, "step": 0.1}


def side_cheek_fill(landmarks, strength):
    return shape_handles(landmarks, strength, SIDE_CHEEK, SIDE_CHEEK_POINTS, outward, SIDE_CHEEK_ANCHORS)


FILTERS = {
    "F5_side_cheek": {"engine": "shape", "fn": side_cheek_fill, "tuning": SIDE_CHEEK, "ui": SIDE_CHEEK_UI},
}
