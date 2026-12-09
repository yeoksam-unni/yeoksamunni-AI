"""Filter lab: try filters on a photo with live sliders.

    python filter_lab.py        # then open http://127.0.0.1:7860

Pick a photo (or upload one), move the filter sliders, and tune the values in the
"튜닝" section. Copy the tuning JSON back into the filter module once it looks right.
Needs face_landmarker.task in this folder and the packages in requirements-dev.txt.
"""
import json
from pathlib import Path

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np

from face_segment import load_photo, points
from engines.shading import stroke_layers
from filters import BRUSH_FILTERS, FILTERS, TUNING, UI, apply_filters, shade_strokes, warp_handles
from filters.face_frame import face_frame

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "face_landmarker.task"
PHOTO_DIR = ROOT / "photos"
PREVIEW_LONG_SIDE = 1024   # the lab edits a downscaled copy so sliders stay responsive

TUNING_KEYS = [(group, key) for group, values in TUNING.items() for key in values]

_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), num_faces=2)
detector = mp.tasks.vision.FaceLandmarker.create_from_options(_options)


def photo_choices():
    return sorted(p.name for p in PHOTO_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def detect(pixels):
    """(landmarks (468, 2), depth (468,))."""
    try:
        return points(detector, mp, np.ascontiguousarray(pixels), depth=True)
    except ValueError as error:
        raise gr.Error(f"얼굴을 찾지 못했어요: {error}")


def prepare(pixels):
    """Crop around the face, shrink for preview, find landmarks. Returns lab state."""
    if pixels is None:
        return None
    pixels = np.ascontiguousarray(pixels[..., :3])
    # Crop first so a small face in a big photo keeps its detail after shrinking.
    rows, cols = face_crop(detect(pixels)[0], pixels.shape, pad=0.6)
    pixels = pixels[rows, cols]
    scale = PREVIEW_LONG_SIDE / max(pixels.shape[:2])
    if scale < 1:
        pixels = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pixels = np.ascontiguousarray(pixels)
    landmarks, depth = detect(pixels)
    return {"pixels": pixels, "landmarks": landmarks, "depth": depth, "masks": {}}


def load_named(name):
    return prepare(load_photo(PHOTO_DIR / name)) if name else None


BRUSH_FEATHER = 0.004   # softness of the painted edge (face height)
BRUSH_START = 5         # brush sliders start here, so painting shows an effect straight away


def painted_mask(editor, state):
    """0-1 float mask of what was painted in an ImageEditor value, softened at the edge."""
    if not editor or state is None:
        return None
    layers = [layer for layer in editor.get("layers") or [] if layer is not None]
    if not layers:
        return None
    alpha = np.max([np.asarray(layer)[..., 3] for layer in layers], axis=0) > 0
    if alpha.shape != state["pixels"].shape[:2] or not alpha.any():
        return None
    sigma = BRUSH_FEATHER * face_frame(state["landmarks"]).height
    return cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), max(sigma, 0.5))


def store_paint(tool):
    def store(state, editor):
        if state is not None:
            state["masks"][tool] = painted_mask(editor, state)
        return state
    return store


def fold_score(field):
    """Smallest local area ratio of the mapping. Below 0 the image folds over itself."""
    small = field[::4, ::4]
    dfx_dy, dfx_dx = np.gradient(small[..., 0], 4)
    dfy_dy, dfy_dx = np.gradient(small[..., 1], 4)
    return float(((1 - dfx_dx) * (1 - dfy_dy) - dfx_dy * dfy_dx).min())


def face_crop(landmarks, shape, pad=0.35):
    lo, hi = landmarks.min(0), landmarks.max(0)
    margin = (hi - lo) * pad
    x0, y0 = np.maximum(lo - margin, 0).astype(int)
    x1, y1 = np.minimum(hi + margin, [shape[1], shape[0]]).astype(int)
    return slice(y0, y1), slice(x0, x1)


def draw_handles(image, landmarks, handles, radius):
    out = image.copy()
    for index in handles.anchors:
        cv2.circle(out, tuple(np.round(landmarks[index]).astype(int)), radius, (60, 120, 255), -1)
    for index, move in handles.moves.items():
        start = tuple(np.round(landmarks[index]).astype(int))
        end = tuple(np.round(landmarks[index] + move).astype(int))
        cv2.line(out, start, end, (255, 255, 0), max(1, radius // 2))
        cv2.circle(out, start, radius, (255, 60, 60), -1)
        cv2.circle(out, end, radius, (60, 220, 60), -1)
    return out


def draw_heat(image, field):
    shift = np.linalg.norm(field, axis=-1)
    if shift.max() < 0.1:
        return image
    heat = cv2.applyColorMap((shift / shift.max() * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    alpha = np.clip(shift / shift.max(), 0, 1)[..., None] * 0.55
    return (image * (1 - alpha) + heat * alpha).astype(np.uint8)


def draw_shading(image, landmarks, edits):
    """Tint where shading filters act: yellow = raised (filler), green = fold fill."""
    strokes = shade_strokes(landmarks, edits)
    if not strokes:
        return image
    lift, fill = stroke_layers(image.shape[:2], strokes)
    layers = [(lift, (255, 220, 0)), (fill, (0, 220, 120))]
    out = image.astype(np.float32)
    for layer, colour in layers:
        if layer.max() > 1e-4:
            alpha = (layer / layer.max() * 0.6)[..., None]
            out = out * (1 - alpha) + np.array(colour, np.float32) * alpha
    return out.astype(np.uint8)


def render(state, zoom, show_handles, show_heat, show_shading, *values):
    if state is None:
        return None, None, "사진을 골라 주세요.", "", None
    strengths = values[:len(FILTERS)]
    for (group, key), value in zip(TUNING_KEYS, values[len(FILTERS):]):
        TUNING[group][key] = float(value)

    pixels, landmarks = state["pixels"], state["landmarks"]
    edits = dict(zip(FILTERS, strengths))
    edited, field, moved = apply_filters(pixels, landmarks, edits, state["depth"], state["masks"])

    height = face_frame(landmarks).height
    shift = np.linalg.norm(field, axis=-1)
    fold = fold_score(field)
    warning = "  ⚠️ 이미지가 접히기 시작함 (이동량↓ 또는 sigma↑)" if fold < 0.3 else ""
    info = (f"얼굴 높이 {height:.0f}px · 최대 이동 {shift.max():.1f}px "
            f"(얼굴 높이의 {shift.max() / height * 100:.1f}%) · 최소 면적비 {fold:.2f}{warning}")

    radius = max(2, round(height / 120))
    if show_heat:
        edited = draw_heat(edited, field)
    if show_shading:
        edited = draw_shading(edited, moved, edits)
    if show_handles:
        edited = draw_handles(edited, landmarks, warp_handles(landmarks, edits), radius)
    before = pixels
    if zoom:
        rows, cols = face_crop(landmarks, pixels.shape)
        before, edited = before[rows, cols], edited[rows, cols]
    tuning = json.dumps({g: dict(v) for g, v in TUNING.items()}, indent=2, ensure_ascii=False)
    return before, edited, info, tuning, edited


def build():
    with gr.Blocks(title="Filter lab") as demo:
        gr.Markdown("## 필터 실험실\n슬라이더를 움직이면 오른쪽 결과가 바로 바뀌어요. "
                    "빨강 = 옮길 점(원래 위치), 초록 = 옮긴 위치, 파랑 = 고정점. "
                    "명암 영역: 노랑 = 볼록하게 올리는 곳(필러), 초록 = 주름 채우기.")
        state = gr.State()
        with gr.Row():
            with gr.Column(scale=1):
                choices = photo_choices()
                photo = gr.Dropdown(choices, value=choices[0] if choices else None, label="사진 (photos/)")
                upload = gr.Image(type="numpy", label="또는 사진 올리기", height=160)
                zoom = gr.Checkbox(True, label="얼굴 확대")
                show_handles = gr.Checkbox(False, label="손잡이 점 표시")
                show_heat = gr.Checkbox(False, label="이동량 히트맵")
                show_shading = gr.Checkbox(False, label="명암 영역 표시")
                strength_sliders = [gr.Slider(0, UI[name]["max"], BRUSH_START if name in BRUSH_FILTERS else 0,
                                              step=UI[name]["step"], label=UI[name]["label"])
                                    for name in FILTERS]
                reset = gr.Button("필터 초기화")
                with gr.Accordion("튜닝 (얼굴 높이 대비 비율)", open=False):
                    tuning_sliders = [
                        gr.Slider(TUNING[g][k] / 10, TUNING[g][k] * 3, TUNING[g][k],
                                  step=TUNING[g][k] / 20, label=f"{g} · {k}")
                        for g, k in TUNING_KEYS]
                    tuning_json = gr.Code(language="json", label="현재 튜닝값 (코드에 옮겨 적기)")
            with gr.Column(scale=3):
                info = gr.Markdown()
                with gr.Row():
                    before = gr.Image(label="원본", interactive=False)
                    after = gr.Image(label="결과", interactive=False)
                gr.Markdown("### 🖌️ 피부 브러시\n사진 위에 칠한 곳에만 적용돼요. 세기는 왼쪽 슬라이더로 정해요. "
                            "눈·눈썹·입술은 칠해도 자동으로 빠져요. 지우개로 지우거나 휴지통으로 전부 지울 수 있어요.")
                editors = {}
                with gr.Row():
                    with gr.Column():
                        with gr.Tabs():
                            for tool in BRUSH_FILTERS:
                                with gr.Tab(UI[tool]["label"]):
                                    editors[tool] = gr.ImageEditor(
                                        type="numpy", sources=(), transforms=(), layers=False, height=560,
                                        brush=gr.Brush(colors=[("#ff3c78", 0.45)], color_mode="fixed",
                                                       default_size=24),
                                        label="칠하기", show_label=False)
                    brush_after = gr.Image(label="결과 (칠하면 바로 반영)", interactive=False, height=600)

        inputs = [state, zoom, show_handles, show_heat, show_shading, *strength_sliders, *tuning_sliders]
        outputs = [before, after, info, tuning_json, brush_after]
        for control in [zoom, show_handles, show_heat, show_shading, *strength_sliders, *tuning_sliders]:
            control.change(render, inputs, outputs, trigger_mode="always_last", show_progress="hidden")
        for tool, editor in editors.items():
            editor.change(store_paint(tool), [state, editor], state, trigger_mode="always_last",
                          show_progress="hidden").then(render, inputs, outputs, show_progress="hidden")

        def canvases(st):   # a fresh, unpainted canvas of the current photo for every brush tool
            values = [None if st is None else st["pixels"] for _ in editors]
            return values[0] if len(values) == 1 else values   # one output takes a bare value
        editor_list = list(editors.values())
        photo.change(load_named, photo, state).then(canvases, state, editor_list).then(render, inputs, outputs)
        upload.upload(prepare, upload, state).then(canvases, state, editor_list).then(render, inputs, outputs)
        reset.click(lambda: [BRUSH_START if n in BRUSH_FILTERS else 0 for n in FILTERS], None, strength_sliders)
        demo.load(load_named, photo, state).then(canvases, state, editor_list).then(render, inputs, outputs)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860)
