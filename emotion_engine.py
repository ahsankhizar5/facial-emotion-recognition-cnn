"""Decoupled FER-2013 computer vision preprocessing, DIP filters, ROI cropping, and softmax decoding."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Canonical alphabetical order matching Keras ImageDataGenerator.flow_from_directory()
CLASS_LABELS: Tuple[str, ...] = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
)

# Original hardcoded order in legacy emotion_gui_app.py (swapped indices 4, 5, and 6)
LEGACY_BUGGY_LABELS: Tuple[str, ...] = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)

FER2013_TRAIN_COUNTS: Dict[str, int] = {
    "Angry": 3995,
    "Disgust": 436,
    "Fear": 4097,
    "Happy": 7215,
    "Neutral": 4965,
    "Sad": 4830,
    "Surprise": 3171,
}


def preprocess_face_array(
    image: np.ndarray,
    size: int = 48,
    equalize_hist: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an RGB/BGR/grayscale array into a (1, size, size, 1) float32 tensor and clean uint8 image.

    Note: `equalize_hist` defaults to False so inference matches train_emotion_model.py (`rescale=1./255`).
    Returned `clean_uint8` stays in [0, 255] uint8 and can be passed directly to `cv2.imwrite` without `* 255`.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    if equalize_hist:
        gray_u8 = cv2.equalizeHist(gray_u8)

    resized_u8 = cv2.resize(gray_u8, (size, size), interpolation=cv2.INTER_AREA)
    tensor = (resized_u8.astype(np.float32) / 255.0).reshape(1, size, size, 1)
    return tensor, resized_u8


def decode_softmax(
    probs: Sequence[float],
    top_k: int = 3,
    use_legacy_buggy_order: bool = False,
) -> List[Tuple[str, float]]:
    """Decode a 7-class softmax vector into sorted (label, percentage) tuples."""
    arr = np.asarray(probs, dtype=np.float64).ravel()
    labels = LEGACY_BUGGY_LABELS if use_legacy_buggy_order else CLASS_LABELS
    if arr.shape[0] != len(labels):
        raise ValueError(f"Expected {len(labels)} probabilities, got {arr.shape[0]}.")

    k = max(1, min(int(top_k), len(labels)))
    order = np.argsort(arr)[::-1][:k]
    return [(labels[int(idx)], round(float(arr[int(idx)]) * 100.0, 2)) for idx in order]


def extract_face_roi(
    frame_bgr: np.ndarray,
    cascade_path: Optional[str] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop the largest frontal face when a Haar cascade is available; otherwise return a centered square crop."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Webcam frame is empty or None.")

    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

    resolved_cascade = cascade_path
    if resolved_cascade is None and hasattr(cv2, "data"):
        candidate = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(candidate):
            resolved_cascade = candidate

    if resolved_cascade and os.path.exists(resolved_cascade):
        detector = cv2.CascadeClassifier(resolved_cascade)
        faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda box: int(box[2]) * int(box[3]))
            x, y, fw, fh = int(x), int(y), int(fw), int(fh)
            return frame_bgr[y : y + fh, x : x + fw].copy(), (x, y, fw, fh)

    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return frame_bgr[y0 : y0 + side, x0 : x0 + side].copy(), (x0, y0, side, side)


def apply_dip_filter(image: np.ndarray, filter_type: str) -> np.ndarray:
    """Apply validated digital image processing filters (blur, sharpen, edge, equalize)."""
    if image is None or image.size == 0:
        raise ValueError("Cannot filter an empty or None image.")

    mode = filter_type.strip().lower()
    if mode == "blur":
        return cv2.GaussianBlur(image, (7, 7), 0)
    if mode == "sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)
    if mode == "edge":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return cv2.Canny(gray.astype(np.uint8), 100, 200)
    if mode == "equalize":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return cv2.equalizeHist(gray.astype(np.uint8))

    raise ValueError(f"Unsupported filter_type '{filter_type}'. Choose blur, sharpen, edge, or equalize.")


def compute_balanced_class_weights(
    class_counts: Dict[str, int] = FER2013_TRAIN_COUNTS,
) -> Dict[int, float]:
    """Compute balanced inverse-frequency Keras class weights matching alphabetical indices 0..6."""
    total = float(sum(class_counts.values()))
    n_classes = len(CLASS_LABELS)
    weights: Dict[int, float] = {}
    for idx, label in enumerate(CLASS_LABELS):
        count = class_counts.get(label, 0)
        if count <= 0:
            raise ValueError(f"Class '{label}' must have a positive sample count.")
        weights[idx] = round(total / (n_classes * float(count)), 4)
    return weights


def get_cnn_parameter_breakdown(img_size: int = 48, num_classes: int = 7) -> Dict[str, int]:
    """Return exact trainable parameter counts for the 2-block Sequential CNN in train_emotion_model.py."""
    c1_out = (img_size - 2) // 2  # 48 -> 46 -> 23
    c2_out = (c1_out - 2) // 2    # 23 -> 21 -> 10
    flat_dim = c2_out * c2_out * 64

    conv1_params = (3 * 3 * 1 + 1) * 32
    conv2_params = (3 * 3 * 32 + 1) * 64
    dense1_params = (flat_dim + 1) * 128
    dense2_params = (128 + 1) * num_classes
    total_params = conv1_params + conv2_params + dense1_params + dense2_params

    return {
        "conv1_32": conv1_params,
        "conv2_64": conv2_params,
        "dense_128": dense1_params,
        "dense_out": dense2_params,
        "total": total_params,
    }
