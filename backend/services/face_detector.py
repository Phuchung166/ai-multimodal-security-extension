"""RetinaFace detection and face crops matching the training preprocessing.

The browser performs a small YuNet candidate check first. RetinaFace remains
the server-side detector so the model receives crops produced with the same
30% expanded face box used during training. Frames without a detected face do
not fall back to a center crop and cannot be labelled authentic.
"""
from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np


CROP_MARGIN = 0.30
DETECTOR_THRESHOLD = 0.85
MAX_DETECT_SIDE = 640
MAX_FACE_COUNT = 10


@lru_cache(maxsize=1)
def _retinaface_class():
    # Keep face detection on ONNX Runtime too. This avoids mixing RetinaFace's
    # TensorFlow/Keras 2 graph with the classifier's Keras 3 environment.
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
    from retinaface import RetinaFace
    return RetinaFace


def detect_and_crop_face(
    image: np.ndarray,
    crop_size: int = 380,
    margin: float = CROP_MARGIN,
    min_confidence: float = DETECTOR_THRESHOLD,
) -> tuple[np.ndarray | None, bool, tuple[int, int, int, int] | None]:
    """Return the largest detected face for callers that need one crop."""
    faces = detect_and_crop_faces(image, crop_size, margin, min_confidence)
    if not faces:
        return None, False, None
    crop, bbox = faces[0]
    return crop, True, bbox


def detect_and_crop_faces(
    image: np.ndarray,
    crop_size: int = 380,
    margin: float = CROP_MARGIN,
    min_confidence: float = DETECTOR_THRESHOLD,
    max_faces: int = MAX_FACE_COUNT,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Return face crops and original-image boxes, largest first.

    ``image`` is RGB uint8. RetinaFace receives BGR as in the frame extraction
    path used by training. Bounding boxes are expanded by the same margin used
    for training crops so every detected face follows the model's preprocessing.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Face detector expects an RGB image with three channels.")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        return []
    if max_faces < 1:
        return []

    scale = min(1.0, MAX_DETECT_SIDE / max(height, width))
    if scale < 1.0:
        detect_image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                  interpolation=cv2.INTER_AREA)
    else:
        detect_image = image
    detector_input = cv2.cvtColor(detect_image, cv2.COLOR_RGB2BGR)
    detections = _retinaface_class().detect_faces(
        detector_input,
        threshold=float(min_confidence),
        allow_upscaling=False,
    )
    if not isinstance(detections, dict) or not detections:
        return []

    choices = []
    for detection in detections.values():
        if not isinstance(detection, dict):
            continue
        try:
            confidence = float(detection.get("score", 0.0))
            x1, y1, x2, y2 = map(float, detection["facial_area"])
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < min_confidence or x2 <= x1 or y2 <= y1:
            continue
        choices.append((confidence, (x1, y1, x2, y2)))
    if not choices:
        return []

    choices.sort(
        key=lambda item: max(0, item[1][2] - item[1][0]) * max(0, item[1][3] - item[1][1]),
        reverse=True,
    )
    faces: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for _, (x1, y1, x2, y2) in choices[:max_faces]:
        if scale < 1.0:
            x1, y1, x2, y2 = (value / scale for value in (x1, y1, x2, y2))
        face_w, face_h = x2 - x1, y2 - y1
        left = max(0, int(round(x1 - face_w * margin)))
        top = max(0, int(round(y1 - face_h * margin)))
        right = min(width, int(round(x2 + face_w * margin)))
        bottom = min(height, int(round(y2 + face_h * margin)))
        if right <= left or bottom <= top:
            continue
        crop = cv2.resize(image[top:bottom, left:right], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        faces.append((crop, (left, top, right, bottom)))
    return faces


def detect_faces_count(image: np.ndarray) -> int:
    """Count candidate faces for metadata; detector failures are surfaced."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return 0
    h, w = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    detections = _retinaface_class().detect_faces(
        cv2.cvtColor(small, cv2.COLOR_RGB2BGR), threshold=DETECTOR_THRESHOLD, allow_upscaling=False,
    )
    return len(detections) if isinstance(detections, dict) else 0
