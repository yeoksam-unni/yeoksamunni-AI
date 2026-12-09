"""Skin filters (skin engine): F9 expression lines, F10 pore blur, F11 scars (brushes),
F12 fine lines and firmness, F13 texture and glow, F14 redness and F15 tone (sliders
over the whole face skin).

Brush filters ("brush": True) work where the user painted: the lab (or the app) sends a
0-1 mask in the original photo's pixels; apply_filters bends it along with the photo
and leaves out eyes, brows and lips. Strength 0-10 sets how strongly the painted
area is changed. All sizes below are fractions of face height.
"""
from engines.skin import add_glow, calm_redness, even_tone, lift_lines, smooth_texture
from .face_frame import face_frame


# ---- F9 expression lines (brush): forehead and frown lines ------------------------------
WRINKLE = {
    "amount_per_step": 0.1,  # share of the line depth lifted per slider step (10 -> all)
    "width": 0.008,          # widest line removed; wider = deeper folds too
    "smooth": 0.002,         # softness of the correction (bigger = gentler, less exact)
    "ridge": 0.4,            # how much the bright edge beside a line is lowered too
}
WRINKLE_UI = {"label": "F9 표정 주름 (브러시)", "max": 10, "step": 0.1}


def expression_lines(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = WRINKLE
    return lift_lines(image, mask, min(1.0, strength * t["amount_per_step"]),
                      width=t["width"] * h, smooth=t["smooth"] * h, ridge=t["ridge"])


# ---- F10 pore blur (brush) --------------------------------------------------------------
PORE = {
    "amount_per_step": 0.1,  # share of the pore layer removed per slider step (10 -> all)
    "radius": 0.006,         # pore size that gets smoothed
    "grain": 0.0012,         # finer than this is skin grain ...
    "grain_keep": 0.6,       # ... and this share of it is put back
    "eps": 16.0,             # edge threshold (Lab L units squared): bigger = smooths more edges
    "colour": 0.5,           # share applied to colour too (evens small red/brown specks)
}
PORE_UI = {"label": "F10 모공 블러 (브러시)", "max": 10, "step": 0.1}


def pore_blur(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = PORE
    return smooth_texture(image, mask, min(1.0, strength * t["amount_per_step"]),
                          radius=t["radius"] * h, grain=t["grain"] * h, grain_keep=t["grain_keep"],
                          eps=t["eps"], colour=t["colour"])


# ---- F11 scars and unevenness (brush): acne marks flattened, pores kept ----------------
SCAR = {
    "amount_per_step": 0.1,  # share of the unevenness removed per slider step (10 -> all)
    "radius": 0.018,         # size of the bumps, pits and marks that get evened
    "grain": 0.004,          # finer than this (pores, grain) is kept ...
    "grain_keep": 0.9,       # ... at this share
    "eps": 30.0,             # edge threshold: scars have more contrast than pores
    "colour": 0.7,           # also evens red and brown marks
}
SCAR_UI = {"label": "F11 요철·흉터 (브러시)", "max": 10, "step": 0.1}


def scar_smooth(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = SCAR
    return smooth_texture(image, mask, min(1.0, strength * t["amount_per_step"]),
                          radius=t["radius"] * h, grain=t["grain"] * h, grain_keep=t["grain_keep"],
                          eps=t["eps"], colour=t["colour"])


# ---- F12 fine lines and firmness (slider): crepey fine lines over the whole face -------
FIRM = {
    "amount_per_step": 0.08,  # share of the fine-line depth lifted per step (10 -> 80 %)
    "width": 0.004,           # widest line counted as a fine line (deeper ones are F9)
    "smooth": 0.0012,         # softness of the correction
    "ridge": 0.3,             # how much the bright edge beside a line is lowered
    "limit": 6.0,             # lines up to this depth (Lab L) are lifted; nostrils, hair stay
    "crepe_radius": 0.008,    # crepey mid-size texture that is evened (firmer look) ...
    "crepe_grain": 0.0025,    # ... keeping pores and grain finer than this
    "crepe_amount": 0.5,      # share of that evening at full strength
}
FIRM_UI = {"label": "F12 탄력·잔주름", "max": 10, "step": 0.1}


def firmness(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = FIRM
    amount = min(1.0, strength * t["amount_per_step"])
    out = lift_lines(image, mask, amount, width=t["width"] * h, smooth=t["smooth"] * h,
                     ridge=t["ridge"], limit=t["limit"])
    return smooth_texture(out, mask, min(1.0, strength * 0.1) * t["crepe_amount"],
                          radius=t["crepe_radius"] * h, grain=t["crepe_grain"] * h, grain_keep=0.9,
                          eps=20.0, colour=0.0)


# ---- F13 texture and glow (slider): smoother grain plus a dewy glow from the photo's light
GLOW = {
    "amount_per_step": 0.1,   # glow per step (10 -> full)
    "sheen": 0.12,            # broad soft glow on the planes facing the light
    "shine": 0.25,            # tighter highlight on the high points
    "sheen_power": 6.0,       # spread of the sheen (bigger = smaller area)
    "shine_power": 40.0,      # spread of the shine
    "texture": 0.4,           # share of pore smoothing at full strength (smooth skin glows evenly)
    "surface_smooth": 0.025,  # smoothing of the face surface (as in the shading engine)
    "edge": 0.05,             # glow fades out over this distance inside the face outline
    "base": 0.008,            # glow lies smooth over lines and pores below this size
}
GLOW_UI = {"label": "F13 결·윤광", "max": 10, "step": 0.1}
GLOW_WORK_HEIGHT = 500        # surface worked out at about this face height, for speed


def glow(image, landmarks, strength, mask, depth):
    h = face_frame(landmarks).height
    t = GLOW
    amount = min(1.0, strength * t["amount_per_step"])
    p = PORE
    out = smooth_texture(image, mask, amount * t["texture"], radius=p["radius"] * h, grain=p["grain"] * h,
                         grain_keep=p["grain_keep"], eps=p["eps"], colour=0.3)
    return add_glow(out, mask, landmarks, depth, amount, sheen=t["sheen"], shine=t["shine"],
                    sheen_power=t["sheen_power"], shine_power=t["shine_power"],
                    scale=min(1.0, GLOW_WORK_HEIGHT / h), smooth=t["surface_smooth"] * h,
                    edge=t["edge"] * h, base=t["base"] * h)


# ---- F14 redness (slider): red patches on cheeks and nose calm down ---------------------
REDNESS = {
    "amount_per_step": 0.1,  # share of the excess redness removed per step (10 -> all)
    "sigma": 0.01,           # size of a red patch (smaller specks are F10/F11's job)
    "reference": 35,         # the person's usual redness: this percentile of the face skin
    "start": 1.0,            # excess below this (a* units) counts as normal and stays
}
REDNESS_UI = {"label": "F14 홍조", "max": 10, "step": 0.1}


def redness(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = REDNESS
    return calm_redness(image, mask, min(1.0, strength * t["amount_per_step"]),
                        sigma=t["sigma"] * h, reference=t["reference"], start=t["start"])


# ---- F15 tone (slider): dark, dull and brownish patches evened ---------------------------
TONE = {
    "amount_per_step": 0.1,  # share of the unevenness removed per step (10 -> all)
    "small": 0.008,          # patch size (blemish, freckle cluster, dull area)
    "large": 0.06,           # beyond this the face's own shape and light, which stays
    "limit": 8.0,            # dark patches up to this (Lab L) are lifted; twice this and deeper stay
    "colour": 0.6,           # share of the brown/yellow and red excess removed too
}
TONE_UI = {"label": "F15 톤 균일", "max": 10, "step": 0.1}


def tone(image, landmarks, strength, mask):
    h = face_frame(landmarks).height
    t = TONE
    return even_tone(image, mask, min(1.0, strength * t["amount_per_step"]),
                     small=t["small"] * h, large=t["large"] * h, limit=t["limit"], colour=t["colour"])


FILTERS = {
    "F9_wrinkles": {"engine": "skin", "brush": True, "fn": expression_lines, "tuning": WRINKLE, "ui": WRINKLE_UI},
    "F10_pores": {"engine": "skin", "brush": True, "fn": pore_blur, "tuning": PORE, "ui": PORE_UI},
    "F11_scars": {"engine": "skin", "brush": True, "fn": scar_smooth, "tuning": SCAR, "ui": SCAR_UI},
    "F12_firmness": {"engine": "skin", "fn": firmness, "tuning": FIRM, "ui": FIRM_UI},
    "F13_glow": {"engine": "skin", "depth": True, "fn": glow, "tuning": GLOW, "ui": GLOW_UI},
    "F14_redness": {"engine": "skin", "fn": redness, "tuning": REDNESS, "ui": REDNESS_UI},
    "F15_tone": {"engine": "skin", "fn": tone, "tuning": TONE, "ui": TONE_UI},
}
