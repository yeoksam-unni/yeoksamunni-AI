"""Jaw filters (shape engine): F1 jaw lift, F2 lower-face slim, F3 square jaw, F4 under-jaw line.

Every filter here has three parts you can change without touching the code:
- *_POINTS: landmark index -> share of the movement (1 = full amount)
- tuning dict: per_step / sigma / anchor_sigma are fractions of face height
- *_UI: slider label, maximum and step size
Max movement = max * per_step (fraction of face height). Check the point indices in
filter_lab.py with "손잡이 점 표시" before tuning.
"""
from .common import inward, shape_handles, unit

MOUTH_NOSE = [61, 291, 0, 17, 1]
CHIN = [152, 148, 377]

# ---- F1 jaw lift: pull the lower outline up and slightly toward the ears -------------
JAW_LIFT_POINTS = {172: 1.0, 136: 1.0, 150: 1.0, 149: 1.0, 176: 1.0,
                   397: 1.0, 365: 1.0, 379: 1.0, 378: 1.0, 400: 1.0}
JAW_LIFT_ANCHORS = MOUTH_NOSE
JAW_LIFT = {
    "per_step": 0.003,   # 슬라이더 한 칸 마다 바뀌는 값의 크기
    "outward": 0.35,     # how much the lift leans toward the ears (0 = straight up)
    "sigma": 0.12,       # spread of the bend
    "anchor_sigma": 0.06,
}
JAW_LIFT_UI = {"label": "F1 턱선 리프팅", "max": 10, "step": 0.1}


def jaw_lift(landmarks, strength):
    def direction(lm, frame, index):
        return frame.up + frame.outward(lm[index]) * JAW_LIFT["outward"]
    return shape_handles(landmarks, strength, JAW_LIFT, JAW_LIFT_POINTS, direction, JAW_LIFT_ANCHORS)


# ---- F2 lower-face slim (fat): lower cheeks in, jaw angle and chin mostly kept -------
LOWER_SLIM_POINTS = {93: 0.4, 132: 1.0, 58: 0.9, 172: 0.5, 136: 0.25,
                     323: 0.4, 361: 1.0, 288: 0.9, 397: 0.5, 365: 0.25}
LOWER_SLIM_ANCHORS = MOUTH_NOSE + CHIN + [33, 263]
LOWER_SLIM = {"per_step": 0.003, "sigma": 0.12, "anchor_sigma": 0.06}
LOWER_SLIM_UI = {"label": "F2 하관 슬림", "max": 10, "step": 0.1}


def lower_slim(landmarks, strength):
    return shape_handles(landmarks, strength, LOWER_SLIM, LOWER_SLIM_POINTS, inward, LOWER_SLIM_ANCHORS)


# ---- F3 square jaw: only the jaw angle moves in (masseter) ---------------------------
SQUARE_JAW_POINTS = {172: 1.0, 58: 0.8, 136: 0.6, 397: 1.0, 288: 0.8, 365: 0.6}
SQUARE_JAW_ANCHORS = MOUTH_NOSE + CHIN + [93, 323, 234, 454]
SQUARE_JAW = {"per_step": 0.003, "sigma": 0.07, "anchor_sigma": 0.05}
SQUARE_JAW_UI = {"label": "F3 사각턱 축소", "max": 10, "step": 0.1}


def square_jaw(landmarks, strength):
    return shape_handles(landmarks, strength, SQUARE_JAW, SQUARE_JAW_POINTS, inward, SQUARE_JAW_ANCHORS)


# ---- F4 under-jaw line (침샘 보톡스): lower outline between angle and chin tightens in and up
UNDER_JAW_POINTS = {136: 0.6, 150: 1.0, 149: 0.8, 365: 0.6, 379: 1.0, 378: 0.8}
UNDER_JAW_ANCHORS = [61, 291, 152, 172, 397]
UNDER_JAW = {"per_step": 0.0015, "up": 0.5, "sigma": 0.06, "anchor_sigma": 0.05}
UNDER_JAW_UI = {"label": "F4 턱 아래 라인", "max": 10, "step": 0.1}


def under_jaw(landmarks, strength):
    def direction(lm, frame, index):
        return unit(inward(lm, frame, index)) + frame.up * UNDER_JAW["up"]
    return shape_handles(landmarks, strength, UNDER_JAW, UNDER_JAW_POINTS, direction, UNDER_JAW_ANCHORS)


# ---- F5 턱끝 (길이) chin filler: the chin tip grows downward ---------------------------
# Midline above the chin tip: 17 (lower lip) -> 200 -> 199 -> 175 -> 152 (chin tip).
CHIN_FILL_POINTS = {152: 1.0, 148: 0.85, 377: 0.85, 175: 0.7, 176: 0.5, 400: 0.5, 199: 0.35}
CHIN_FILL_ANCHORS = [17, 14, 61, 291,   # lower lip and mouth corners stay
                     172, 397, 136, 365]  # jaw angle stays
CHIN_FILL = {"per_step": 0.002, "sigma": 0.06, "anchor_sigma": 0.04}
CHIN_FILL_UI = {"label": "F5 턱끝 (길이)", "max": 10, "step": 0.1}


def chin_fill(landmarks, strength):
    def direction(lm, frame, index):
        return -frame.up
    return shape_handles(landmarks, strength, CHIN_FILL, CHIN_FILL_POINTS, direction, CHIN_FILL_ANCHORS)


FILTERS = {
    "F1_jaw_lift": {"fn": jaw_lift, "tuning": JAW_LIFT, "ui": JAW_LIFT_UI},
    "F2_lower_slim": {"fn": lower_slim, "tuning": LOWER_SLIM, "ui": LOWER_SLIM_UI},
    "F3_square_jaw": {"fn": square_jaw, "tuning": SQUARE_JAW, "ui": SQUARE_JAW_UI},
    "F4_under_jaw": {"fn": under_jaw, "tuning": UNDER_JAW, "ui": UNDER_JAW_UI},
    "F5_chin_length": {"fn": chin_fill, "tuning": CHIN_FILL, "ui": CHIN_FILL_UI},
}
