"""Segment face regions in one photo by transferring a CVAT reference mask.

Library use (e.g. from an API server; load once, call per photo):

    with FaceSegmenter(reference, annotations, model, skin_model) as segmenter:
        mask, landmarks = segmenter.segment(load_photo(photo))

CLI use (writes <stem>_mask.png and <stem>.json for frontend development):

    python face_segment.py --reference photos/IMG_3096.jpeg --annotations reference_masks \
        --model face_landmarker.task --photo photos/IMG_01.png --out-dir outputs
"""
import argparse
import io
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial import Delaunay

# 이미지 로딩 후 RGB 넘파이 배열로 바꿈
def load_photo(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))

#CVAT export(zip 파일 또는 압축 푼 폴더)에서 파일 하나를 bytes로 읽음
def read_member(archive_path, name):
    archive_path = Path(archive_path)
    if archive_path.is_dir():
        return (archive_path / name).read_bytes()
    with ZipFile(archive_path) as archive:
        return archive.read(name)


#zip파일(또는 폴더) 안에 있는 reference data, segmentation 마스크 찾음
def reference_data(archive_path, photo_path):
    labelmap = read_member(archive_path, "labelmap.txt")
    member = f"SegmentationClass/{Path(photo_path).stem}.png"
    with Image.open(io.BytesIO(read_member(archive_path, member))) as image:
        mask = np.array(image.convert("RGB"))
        if image.mode in ("L", "I", "I;16"):
            raise ValueError("Use a CVAT RGB or palette PNG export with labelmap.txt.")
    for line in labelmap.decode("utf-8-sig").splitlines():
        fields = line.split(":")
        if fields[0].strip().lower() == "background":
            return mask, labelmap, tuple(map(int, fields[1].split(",")))
    raise ValueError("Missing background color in labelmap.txt")


#labelmap을 {부위 이름: (R, G, B)} 딕셔너리 형태로 바꿈
def parse_labelmap(labelmap):
    """Return {label name: (r, g, b)} from CVAT labelmap.txt bytes."""
    colors = {}
    for line in labelmap.decode("utf-8-sig").splitlines():
        if ":" in line and not line.startswith("#"):
            name, rgb = line.split(":")[:2]
            colors[name] = tuple(map(int, rgb.split(",")))
    return colors

#사진에서 얼굴 랜드마크의 468개 픽셀 좌표 구함
#mp -> MediaPipe로 좌표는 0~1 사이 비율 : 너비, 높이를 곱해 픽셀 좌표로
def points(detector, mp, pixels, depth=False):
    """(468, 2) landmark pixels. depth=True also returns each landmark's height toward the
    camera in pixels (MediaPipe z flipped and scaled like x), used by the shading filters."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
    faces = detector.detect(image).face_landmarks
    if len(faces) != 1: #얼굴이 정확히 1개가 아니면 에러남
        raise ValueError(f"Expected one detectable face, found {len(faces)}")
    height, width = pixels.shape[:2]
    landmarks = np.array([(p.x * (width - 1), p.y * (height - 1)) for p in faces[0][:468]])
    if not depth:
        return landmarks
    return landmarks, np.array([-p.z * (width - 1) for p in faces[0][:468]])

#reference mask를 삼각형 단위로 새 사진 모양에 맞게 휘어서(wrap) 옮기기
#뒤집힌 삼각형을 건너뛰기 때문에 고개 많이 돌린 사진을 잘 읽지 못함
def transfer(mask, source, target, triangles, shape, background):
    height, width = shape
    result = np.empty((height, width, 3), dtype=np.uint8)
    result[:] = background
    for indices in triangles:
        dst = target[indices]
        src = source[indices]
        basis = (dst[1:] - dst[0]).T
        determinant = np.linalg.det(basis)
        if abs(determinant) < 1e-6 or determinant * np.linalg.det((src[1:] - src[0]).T) <= 0:
            continue
        x0, y0 = np.maximum(np.floor(dst.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(dst.max(axis=0)).astype(int), [width-1, height-1])
        if x0 > x1 or y0 > y1:
            continue
        y, x = np.mgrid[y0:y1+1, x0:x1+1]
        uv = (np.stack((x, y), axis=-1) - dst[0]) @ np.linalg.inv(basis).T
        inside = (uv.min(axis=-1) >= -1e-7) & (uv.sum(axis=-1) <= 1+1e-7)

        xy = np.rint(src[0] + uv[inside] @ (src[1:] - src[0])).astype(int)
        valid = ((xy >= 0) & (xy < [mask.shape[1], mask.shape[0]])).all(axis=1)
        result[y[inside][valid], x[inside][valid]] = mask[xy[valid, 1], xy[valid, 0]]
    return result

#이미 영역을 실제로 보이는 피부에 맞게 다시 그림
def refine_forehead(mask, pixels, landmarks, segmenter, mp, forehead, background):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
    segmentation = segmenter.segment(image)
    face_skin = segmentation.category_mask.numpy_view().reshape(mask.shape[:2]) == 3  # SelfieMulticlass face-skin
    # Follow the upper brows, extending only the search window toward the scalp.
    #양쪽 눈썹 윗선 점 10개
    brow = landmarks[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]]
    #눈썹 중심 - 턱 끝
    up = brow.mean(axis=0) - landmarks[152]
    #얼굴 좌우 끝
    sides = landmarks[[127, 356]]
    outline = np.vstack([sides[0], brow, sides[1], sides[1] + up, sides[0] + up])
    region = Image.new("L", (mask.shape[1], mask.shape[0]))
    ImageDraw.Draw(region).polygon([tuple(point) for point in outline], fill=1)
    mask[(mask == forehead).all(axis=2)] = background
    available = (mask == background).all(axis=2)
    mask[available & np.asarray(region).astype(bool) & face_skin] = forehead

#모델과 reference data를 한 번만 로드하고 사진마다 segment 호출
class FaceSegmenter:
    """Loads the reference mask and MediaPipe models once; segments photos on demand."""

    def __init__(self, reference, annotations, model, skin_model=None):
        import mediapipe as mp
        self._mp = mp
        vision = mp.tasks.vision

        self.mask, self.labelmap, self.background = reference_data(annotations, reference)
        self.labels = parse_labelmap(self.labelmap)
        ref = load_photo(reference)
        if self.mask.shape != ref.shape:
            raise ValueError("Reference photo and CVAT mask dimensions differ.")

        self._stack = ExitStack()
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), num_faces=2)
            self.detector = self._stack.enter_context(vision.FaceLandmarker.create_from_options(options))
            self.segmenter = None
            self.forehead = None
            if skin_model:
                if "forehead" not in self.labels:
                    raise ValueError("Forehead refinement requires a forehead label.")
                self.forehead = self.labels["forehead"]
                skin_options = vision.ImageSegmenterOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(skin_model)),
                    output_category_mask=True, output_confidence_masks=False)
                self.segmenter = self._stack.enter_context(
                    vision.ImageSegmenter.create_from_options(skin_options))
            self.source = points(self.detector, mp, ref)
            self.triangles = Delaunay(self.source).simplices
        except BaseException:
            self._stack.close()
            raise

    def segment(self, pixels, depth=False):
        """RGB uint8 array -> (RGB label mask, landmarks as a (468, 2) pixel array).

        depth=True adds a third value: each landmark's height toward the camera (468,).
        Raises ValueError unless exactly one face is detected.
        """
        target, heights = points(self.detector, self._mp, pixels, depth=True)
        mask = transfer(self.mask, self.source, target, self.triangles, pixels.shape[:2], self.background)
        if self.segmenter:
            refine_forehead(mask, pixels, target, self.segmenter, self._mp, self.forehead, self.background)
        return (mask, target, heights) if depth else (mask, target)

    def close(self):
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ["reference", "annotations", "model", "photo", "out_dir"]:
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--skin-model", type=Path, help="SelfieMulticlass .tflite for visible forehead refinement")
    args = parser.parse_args()

    mask_path = args.out_dir / f"{args.photo.stem}_mask.png"
    json_path = args.out_dir / f"{args.photo.stem}.json"
    if mask_path.exists() or json_path.exists():
        parser.error(f"Output for {args.photo.stem} already exists in {args.out_dir}.")

    pixels = load_photo(args.photo)
    try:
        with FaceSegmenter(args.reference, args.annotations, args.model, args.skin_model) as segmenter:
            mask, landmarks, depth = segmenter.segment(pixels, depth=True)
            labels = segmenter.labels
    except ValueError as error:
        parser.error(f"{args.photo.name}: {error}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(mask_path)
    height, width = pixels.shape[:2]
    json_path.write_text(json.dumps({
        "width": width,
        "height": height,
        "landmarks": np.round(landmarks, 2).tolist(),
        "depth": np.round(depth, 2).tolist(),
        "labels": {name: list(rgb) for name, rgb in labels.items()},
    }), encoding="utf-8")
    print(f"Wrote {mask_path} and {json_path}")


if __name__ == "__main__":
    main()
