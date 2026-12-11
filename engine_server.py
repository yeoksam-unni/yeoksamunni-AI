"""AI engine HTTP server: face analysis, filter rendering and rule-based recommendation.

Only the Spring Boot back-end calls this server. Every request must carry the shared
key in the X-Engine-Key header (env ENGINE_KEY); the server never stores photos.

    ENGINE_KEY=... uvicorn engine_server:app --port 8000

Environment:
    ENGINE_KEY        shared secret with the back-end (required)
    ENGINE_MODEL      face_landmarker.task path (default: ./face_landmarker.task)
    ENGINE_REFERENCE  reference photo for region masks (optional)
    ENGINE_ANNOTATIONS CVAT export folder/zip for that photo (optional)
    ENGINE_SKIN_MODEL selfie_multiclass .tflite for forehead refinement (optional)
"""
import base64
import io
import os
import secrets
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from face_segment import FaceSegmenter, points
from filters import BRUSH_FILTERS, FILTERS, apply_filters, skin_area
from filters.face_frame import face_frame
from recommend import PREFERENCES, recommend

ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("ENGINE_MODEL", ROOT / "face_landmarker.task"))
ENGINE_KEY = os.environ.get("ENGINE_KEY", "")
LONG_SIDE = 1024            # photos are cropped around the face and shrunk to this
CROP_PAD = 0.6
BRUSH_FEATHER = 0.004       # same softness as the filter lab
MAX_UPLOAD = 15 * 1024 * 1024
JPEG_QUALITY = 92

app = FastAPI(title="역삼언니 AI engine")

_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), num_faces=2)
detector = mp.tasks.vision.FaceLandmarker.create_from_options(_options)

segmenter = None
if os.environ.get("ENGINE_REFERENCE") and os.environ.get("ENGINE_ANNOTATIONS"):
    segmenter = FaceSegmenter(os.environ["ENGINE_REFERENCE"], os.environ["ENGINE_ANNOTATIONS"], MODEL,
                              os.environ.get("ENGINE_SKIN_MODEL") or None)


def check_key(x_engine_key: str = Header(default="")):
    if not ENGINE_KEY or not secrets.compare_digest(x_engine_key, ENGINE_KEY):
        raise HTTPException(status_code=401, detail="bad engine key")


# --- image helpers ---------------------------------------------------------------
def decode_photo(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            return np.ascontiguousarray(np.array(ImageOps.exif_transpose(image).convert("RGB")))
    except Exception:
        raise HTTPException(status_code=400, detail="이미지 파일을 읽을 수 없어요.")


def b64_image(pixels, fmt="JPEG"):
    buffer = io.BytesIO()
    options = {"quality": JPEG_QUALITY} if fmt == "JPEG" else {}
    Image.fromarray(pixels).save(buffer, fmt, **options)
    return base64.b64encode(buffer.getvalue()).decode()


def from_b64(text):
    try:
        return Image.open(io.BytesIO(base64.b64decode(text)))
    except Exception:
        raise HTTPException(status_code=400, detail="잘못된 이미지 데이터예요.")


def detect(pixels):
    try:
        return points(detector, mp, pixels, depth=True)
    except ValueError:
        raise HTTPException(status_code=422, detail="얼굴을 하나만 정면으로 찍은 사진을 올려 주세요.")


def face_crop(landmarks, shape, pad):
    lo, hi = landmarks.min(0), landmarks.max(0)
    margin = (hi - lo) * pad
    x0, y0 = np.maximum(lo - margin, 0).astype(int)
    x1, y1 = np.minimum(hi + margin, [shape[1], shape[0]]).astype(int)
    return slice(y0, y1), slice(x0, x1)


def painted_mask(image, shape, landmarks):
    """Painted PNG (alpha, or brightness if no alpha) -> soft 0-1 mask in photo pixels."""
    pixels = np.asarray(image.convert("RGBA"))
    paint = pixels[..., 3] > 0 if image.mode in ("RGBA", "LA", "P") else pixels[..., :3].max(-1) > 0
    if paint.shape != shape:
        paint = cv2.resize(paint.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not paint.any():
        return None
    sigma = BRUSH_FEATHER * face_frame(landmarks).height
    return cv2.GaussianBlur(paint.astype(np.float32), (0, 0), max(sigma, 0.5))


# --- API -------------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "regions": segmenter is not None}


@app.post("/analyze", dependencies=[Depends(check_key)])
async def analyze(photo: UploadFile = File(...)):
    """Photo -> cropped working photo, landmarks, depth and (if configured) region mask."""
    data = await photo.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="사진은 15MB 이하로 올려 주세요.")
    pixels = decode_photo(data)
    rows, cols = face_crop(detect(pixels)[0], pixels.shape, CROP_PAD)
    pixels = pixels[rows, cols]
    scale = LONG_SIDE / max(pixels.shape[:2])
    if scale < 1:
        pixels = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pixels = np.ascontiguousarray(pixels)

    regions, labels = None, {}
    if segmenter is not None:
        mask, landmarks, depth = segmenter.segment(pixels, depth=True)
        regions = b64_image(mask, "PNG")
        labels = {name: list(rgb) for name, rgb in segmenter.labels.items() if name != "background"}
    else:
        landmarks, depth = detect(pixels)
    return {
        "image": b64_image(pixels),
        "width": int(pixels.shape[1]),
        "height": int(pixels.shape[0]),
        "landmarks": np.round(landmarks, 2).tolist(),
        "depth": np.round(depth, 2).tolist(),
        "regions": regions,
        "labels": labels,
    }


class RenderRequest(BaseModel):
    image: str                                   # base64 working photo from /analyze
    landmarks: list[list[float]]
    depth: list[float] | None = None
    edits: dict[str, float] = Field(default_factory=dict)
    masks: dict[str, str] = Field(default_factory=dict)   # brush filter -> base64 PNG
    regions: str | None = None                   # base64 region PNG, for the F9 forehead/glabella split
    labels: dict[str, list[int]] = Field(default_factory=dict)


@app.post("/render", dependencies=[Depends(check_key)])
def render(body: RenderRequest):
    """Apply filter edits; also measure painted brush areas for the recommender."""
    unknown = set(body.edits) - set(FILTERS)
    if unknown:
        raise HTTPException(status_code=400, detail=f"알 수 없는 필터: {sorted(unknown)}")
    pixels = np.ascontiguousarray(np.asarray(from_b64(body.image).convert("RGB")))
    shape = pixels.shape[:2]
    landmarks = np.asarray(body.landmarks, np.float64)
    if landmarks.shape != (468, 2):
        raise HTTPException(status_code=400, detail="랜드마크 형식이 올바르지 않아요.")
    depth = np.asarray(body.depth, np.float64) if body.depth else None
    edits = {f: float(np.clip(s, 0, 10)) for f, s in body.edits.items()}

    masks = {}
    for name, data in body.masks.items():
        if name in BRUSH_FILTERS:
            mask = painted_mask(from_b64(data), shape, landmarks)
            if mask is not None:
                masks[name] = mask

    edited, _, _ = apply_filters(pixels, landmarks, edits, depth, masks)

    area = skin_area(landmarks, shape)
    total = float(area.sum()) or 1.0
    areas = {name: round(float((mask * area).sum()) / total, 4) for name, mask in masks.items()}

    wrinkle_share = None
    if "F9_wrinkles" in masks and body.regions and body.labels:
        regions = np.asarray(from_b64(body.regions).convert("RGB"))
        if regions.shape[:2] == shape:
            share = {}
            for part, label in (("이마", "forehead"), ("미간", "glabella")):
                if label in body.labels:
                    inside = (regions == np.array(body.labels[label], np.uint8)).all(-1)
                    share[part] = round(float(masks["F9_wrinkles"][inside].sum()), 2)
            if sum(share.values()) > 0:
                wrinkle_share = share
    return {"image": b64_image(edited), "areas": areas, "wrinkle_share": wrinkle_share}


class RecommendRequest(BaseModel):
    edits: dict[str, float] = Field(default_factory=dict)
    areas: dict[str, float] | None = None
    preference: str = "effect"
    booster: str | None = None
    wrinkle_share: dict[str, float] | None = None
    tiers: dict[str, int] | None = None          # admin catalog price tiers
    exclude: list[str] = Field(default_factory=list)   # procedures switched off by an admin


@app.post("/recommend", dependencies=[Depends(check_key)])
def recommend_api(body: RecommendRequest):
    if body.preference not in PREFERENCES:
        raise HTTPException(status_code=400, detail=f"preference는 {PREFERENCES} 중 하나예요.")
    unknown = set(body.edits) - set(FILTERS)
    if unknown:
        raise HTTPException(status_code=400, detail=f"알 수 없는 필터: {sorted(unknown)}")
    return recommend(body.edits, body.areas, body.preference, body.wrinkle_share, body.booster,
                     body.tiers, set(body.exclude))
