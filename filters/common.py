"""Helpers shared by the filters."""
import numpy as np

from engines.warp import WarpHandles
from .face_frame import face_frame


def unit(vector):
    vector = np.asarray(vector, np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def shape_handles(landmarks, strength, tuning, weights, direction, anchors):
    """Build engine handles for one shape filter.

    weights:   {landmark index: share of the movement, 0-1} (1 = moves the full amount)
    direction: function(landmarks, frame, index) -> direction vector (normalised here)
    tuning:    dict with per_step, sigma, anchor_sigma (fractions of face height)
    """
    frame = face_frame(landmarks)
    lm = np.asarray(landmarks, np.float64)
    amount = strength * tuning["per_step"] * frame.height
    handles = WarpHandles()
    for index, weight in weights.items():
        handles.moves[index] = unit(direction(lm, frame, index)) * amount * weight
        handles.sigmas[index] = tuning["sigma"] * frame.height
    for index in anchors:
        if index not in handles.moves:
            handles.anchors.add(index)
            handles.sigmas[index] = tuning["anchor_sigma"] * frame.height
    return handles


def inward(lm, frame, index):
    return -frame.outward(lm[index])


def outward(lm, frame, index):
    return frame.outward(lm[index])


# ---- shading helpers -------------------------------------------------------------------

def between(landmarks, from_ids, to_ids, t):
    """Points a share t of the way from each from_ids landmark to the paired to_ids one."""
    lm = np.asarray(landmarks, np.float64)
    return lm[list(from_ids)] * (1 - t) + lm[list(to_ids)] * t
