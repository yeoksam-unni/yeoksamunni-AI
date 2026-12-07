"""Transfer one CVAT class mask to frontal portraits for manual review."""
import argparse
import io
import tempfile
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial import Delaunay


def load_photo(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def reference_data(archive_path, photo_path):
    with ZipFile(archive_path) as archive:
        labelmap = archive.read("labelmap.txt")
        member = f"SegmentationClass/{photo_path.stem}.png"
        with Image.open(io.BytesIO(archive.read(member))) as image:
            mask = np.array(image.convert("RGB"))
            if image.mode in ("L", "I", "I;16"):
                raise ValueError("Use a CVAT RGB or palette PNG export with labelmap.txt.")
    for line in labelmap.decode("utf-8-sig").splitlines():
        fields = line.split(":")
        if fields[0].strip().lower() == "background":
            return mask, labelmap, tuple(map(int, fields[1].split(",")))
    raise ValueError("Missing background color in labelmap.txt")


def points(detector, mp, pixels):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
    faces = detector.detect(image).face_landmarks
    if len(faces) != 1:
        raise ValueError(f"Expected one detectable face, found {len(faces)}")
    height, width = pixels.shape[:2]
    return np.array([(p.x * (width - 1), p.y * (height - 1)) for p in faces[0][:468]])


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


def refine_forehead(mask, pixels, landmarks, segmenter, mp, forehead, background):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
    segmentation = segmenter.segment(image)
    face_skin = segmentation.category_mask.numpy_view().reshape(mask.shape[:2]) == 3  # SelfieMulticlass face-skin
    # Follow the upper brows, extending only the search window toward the scalp.
    brow = landmarks[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]]
    up = brow.mean(axis=0) - landmarks[152]
    sides = landmarks[[127, 356]]
    outline = np.vstack([sides[0], brow, sides[1], sides[1] + up, sides[0] + up])
    region = Image.new("L", (mask.shape[1], mask.shape[0]))
    ImageDraw.Draw(region).polygon([tuple(point) for point in outline], fill=1)
    mask[(mask == forehead).all(axis=2)] = background
    available = (mask == background).all(axis=2)
    mask[available & np.asarray(region).astype(bool) & face_skin] = forehead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["reference", "annotations", "photos", "model", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--skin-model", type=Path, help="SelfieMulticlass .tflite for visible forehead refinement")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new ZIP path.")
    photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos or len({p.stem.casefold() for p in photos}) != len(photos):
        parser.error("Use a flat folder of photos with unique file stems.")
    mask, labelmap, background = reference_data(args.annotations, args.reference)
    ref = load_photo(args.reference)
    if mask.shape != ref.shape:
        parser.error("Reference photo and CVAT mask dimensions differ.")
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)), num_faces=2)
    with ExitStack() as stack, vision.FaceLandmarker.create_from_options(options) as detector, tempfile.TemporaryDirectory(
        dir=args.output.parent
    ) as temp:
        if args.skin_model:
            colors = dict(line.split(":")[:2] for line in labelmap.decode("utf-8-sig").splitlines()
                          if ":" in line and not line.startswith("#"))
            if "forehead" not in colors:
                parser.error("Forehead refinement requires a forehead label.")
            forehead = tuple(map(int, colors["forehead"].split(",")))
            skin_options = vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(args.skin_model)),
                output_category_mask=True, output_confidence_masks=False)
            segmenter = stack.enter_context(vision.ImageSegmenter.create_from_options(skin_options))
        source = points(detector, mp, ref)
        triangles = Delaunay(source).simplices
        draft = Path(temp) / "annotations.zip"
        with ZipFile(draft, "w", ZIP_DEFLATED) as archive:
            archive.writestr("labelmap.txt", labelmap)
            for photo in photos:
                pixels = load_photo(photo)
                try:
                    target = points(detector, mp, pixels)
                except ValueError as error:
                    raise ValueError(f"{photo.name}: {error}") from error
                predicted = transfer(mask, source, target, triangles, pixels.shape[:2], background)
                if args.skin_model:
                    refine_forehead(predicted, pixels, target, segmenter, mp, forehead, background)
                stream = io.BytesIO()
                Image.fromarray(predicted).save(stream, format="PNG")
                archive.writestr(f"SegmentationClass/{photo.stem}.png", stream.getvalue())
            archive.writestr("ImageSets/Segmentation/default.txt", "".join(p.stem+"\n" for p in photos))
        draft.rename(args.output)
    print(f"Created {args.output} with {len(photos)} draft masks.")


if __name__ == "__main__":
    main()
