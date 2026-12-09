"""Face-relative directions and size, so filter amounts are the same at any photo size or tilt."""
from dataclasses import dataclass

import numpy as np

FOREHEAD_TOP = 10
CHIN = 152
NOSE_TIP = 1


@dataclass(frozen=True)
class FaceFrame:
    height: float        # forehead top to chin, in pixels
    up: np.ndarray       # unit vector toward the forehead (image y points down)
    right: np.ndarray    # unit vector toward the image's right side
    center: np.ndarray   # nose tip

    def outward(self, point):
        """Unit vector from the face's midline toward the side `point` is on."""
        side = np.sign(np.dot(np.asarray(point) - self.center, self.right)) or 1.0
        return self.right * side


def face_frame(landmarks):
    lm = np.asarray(landmarks, np.float64)
    axis = lm[FOREHEAD_TOP] - lm[CHIN]
    height = float(np.linalg.norm(axis))
    up = axis / height
    right = np.array([-up[1], up[0]])
    return FaceFrame(height=height, up=up, right=right, center=lm[NOSE_TIP])
