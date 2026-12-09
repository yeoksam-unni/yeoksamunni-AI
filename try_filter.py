"""Try filters on one photo and save a before/after image.

Landmarks come from face_segment.py's JSON output, so MediaPipe is not needed here:

    python try_filter.py --photo photos/IMG_01.png --landmarks outputs/IMG_01.json \
        --edit F1_jaw_lift=3 --out outputs/IMG_01_F1.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from face_segment import load_photo
from filters import apply_filters


def parse_edit(text):
    name, _, value = text.partition("=")
    return name, float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--edit", type=parse_edit, action="append", required=True,
                        help="filter=strength, repeatable (e.g. --edit F1_jaw_lift=3)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--show-landmarks", action="store_true", help="draw the original landmarks in red on the edited side, to see how far things moved")
    args = parser.parse_args()

    pixels = load_photo(args.photo)
    data = json.loads(args.landmarks.read_text(encoding="utf-8"))
    if (data["height"], data["width"]) != pixels.shape[:2]:
        parser.error("Landmark JSON was made from a photo of a different size.")
    landmarks = np.array(data["landmarks"])

    depth = np.array(data["depth"]) if "depth" in data else None   # needed by shading filters
    edited, field, _ = apply_filters(pixels, landmarks, dict(args.edit), depth)
    shift = np.linalg.norm(field, axis=-1)
    print(f"max shift {shift.max():.1f}px, mean shift inside moved area "
          f"{shift[shift > 0.5].mean() if (shift > 0.5).any() else 0:.1f}px")

    if args.show_landmarks:
        from PIL import ImageDraw
        image = Image.fromarray(edited)
        draw = ImageDraw.Draw(image)
        for x, y in landmarks:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(255, 0, 0))
        edited = np.array(image)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack([pixels, edited])).save(args.out)
    print(f"Wrote {args.out} (left: original, right: edited)")


if __name__ == "__main__":
    main()
