"""Transfer one CVAT class mask to frontal portraits for manual review."""
import argparse
import io
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from face_segment import FaceSegmenter, load_photo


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
    try:
        segmenter = FaceSegmenter(args.reference, args.annotations, args.model, args.skin_model)
    except ValueError as error:
        parser.error(str(error))
    with segmenter, tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        draft = Path(temp) / "annotations.zip"
        with ZipFile(draft, "w", ZIP_DEFLATED) as archive:
            archive.writestr("labelmap.txt", segmenter.labelmap)
            for photo in photos:
                pixels = load_photo(photo)
                try:
                    predicted, _ = segmenter.segment(pixels)
                except ValueError as error:
                    raise ValueError(f"{photo.name}: {error}") from error
                stream = io.BytesIO()
                Image.fromarray(predicted).save(stream, format="PNG")
                archive.writestr(f"SegmentationClass/{photo.stem}.png", stream.getvalue())
            archive.writestr("ImageSets/Segmentation/default.txt", "".join(p.stem+"\n" for p in photos))
        draft.rename(args.output)
    print(f"Created {args.output} with {len(photos)} draft masks.")


if __name__ == "__main__":
    main()
