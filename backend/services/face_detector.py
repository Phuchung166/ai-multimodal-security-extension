"""
DeepGuard AI — Face Detector
Phát hiện khuôn mặt trong ảnh dùng OpenCV Haar Cascade
(nhẹ hơn RetinaFace, không cần GPU, phù hợp cho real-time web)
"""
import logging
import numpy as np
import cv2
from typing import Optional

logger = logging.getLogger(__name__)

# Load Haar cascade 1 lần
_face_cascade: Optional[cv2.CascadeClassifier] = None
_CROP_MARGIN = 0.30     # Giống notebook: 30% margin


def _get_cascade() -> cv2.CascadeClassifier:
    global _face_cascade
    if _face_cascade is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)
        if _face_cascade.empty():
            raise RuntimeError("Không load được Haar cascade cho face detection")
        logger.info("[FaceDetector] Haar cascade loaded")
    return _face_cascade


def detect_and_crop_face(
    image: np.ndarray,          # RGB uint8 (H, W, 3)
    crop_size: int = 380,
    margin: float = _CROP_MARGIN,
    min_confidence: float = 0.0,
) -> tuple[Optional[np.ndarray], bool]:
    """
    Phát hiện khuôn mặt lớn nhất trong ảnh.
    Trả về (cropped_face_rgb, face_found).
    Nếu không có mặt → trả về ảnh gốc resize, face_found=False.
    """
    cascade = _get_cascade()

    # Convert sang grayscale để detect
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = image.shape[:2]

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) == 0:
        # Không tìm thấy mặt — dùng center crop
        logger.debug("[FaceDetector] No face found, using center crop")
        crop = _center_crop(image, crop_size)
        return crop, False

    # Lấy mặt lớn nhất
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])

    # Thêm margin
    margin_px_x = int(fw * margin)
    margin_px_y = int(fh * margin)

    x1 = max(0, x - margin_px_x)
    y1 = max(0, y - margin_px_y)
    x2 = min(w, x + fw + margin_px_x)
    y2 = min(h, y + fh + margin_px_y)

    face_crop = image[y1:y2, x1:x2]

    # Resize về crop_size × crop_size (giống notebook)
    face_resized = cv2.resize(face_crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return face_resized, True


def _center_crop(image: np.ndarray, size: int) -> np.ndarray:
    """Center crop rồi resize về (size, size)."""
    h, w = image.shape[:2]
    short = min(h, w)
    top  = (h - short) // 2
    left = (w - short) // 2
    cropped = image[top:top+short, left:left+short]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_LINEAR)


def detect_faces_count(image: np.ndarray) -> int:
    """Đếm số khuôn mặt trong ảnh (dùng cho heuristic)."""
    try:
        cascade = _get_cascade()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return len(faces)
    except Exception:
        return 0
