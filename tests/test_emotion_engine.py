"""Headless NumPy + OpenCV verification suite for emotion_engine.py."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emotion_engine import (  # noqa: E402
    CLASS_LABELS,
    FER2013_TRAIN_COUNTS,
    LEGACY_BUGGY_LABELS,
    apply_dip_filter,
    compute_balanced_class_weights,
    decode_softmax,
    extract_face_roi,
    get_cnn_parameter_breakdown,
    preprocess_face_array,
)


def test_class_labels_match_alphabetical_keras_folder_order():
    train_dir = ROOT / "data" / "train"
    expected_lower = [lbl.lower() for lbl in CLASS_LABELS]
    assert expected_lower == sorted(expected_lower)
    if train_dir.exists():
        disk_folders = sorted(d.name.lower() for d in train_dir.iterdir() if d.is_dir())
        assert expected_lower == disk_folders
    assert CLASS_LABELS[4:] == ("Neutral", "Sad", "Surprise")
    assert LEGACY_BUGGY_LABELS[4:] == ("Sad", "Surprise", "Neutral")


def test_preprocess_returns_clean_uint8_without_negative_overflow():
    # Bright 96x96 RGB synthetic portrait patch (luminance ~220)
    rgb_bright = np.full((96, 96, 3), 220, dtype=np.uint8)
    tensor, saved_u8 = preprocess_face_array(rgb_bright, size=48, equalize_hist=False)

    assert tensor.shape == (1, 48, 48, 1)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, 220.0 / 255.0, atol=1e-4)

    # Clean uint8 stays bright (~220); legacy bug `saved_u8 * 255` wraps to (256 - 220) = 36!
    assert saved_u8.dtype == np.uint8
    assert int(saved_u8.mean()) == 220
    buggy_overflow = (saved_u8 * np.uint8(255)).mean()
    assert int(buggy_overflow) == 36


def test_decode_softmax_exposes_swapped_indices_4_5_6():
    # Simulated softmax where index 5 (Sad in Keras) is highest, index 4 (Neutral) is second
    probs = [0.05, 0.02, 0.04, 0.06, 0.24, 0.52, 0.07]
    fixed_top3 = decode_softmax(probs, top_k=3, use_legacy_buggy_order=False)
    buggy_top3 = decode_softmax(probs, top_k=3, use_legacy_buggy_order=True)

    assert fixed_top3[0] == ("Sad", 52.0)
    assert fixed_top3[1] == ("Neutral", 24.0)
    assert buggy_top3[0] == ("Surprise", 52.0)
    assert buggy_top3[1] == ("Sad", 24.0)


def test_extract_face_roi_returns_square_crop_on_landscape_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    roi, (x, y, w, h) = extract_face_roi(frame, cascade_path="nonexistent_cascade.xml")
    assert w == h == 480
    assert (x, y) == (80, 0)
    assert roi.shape == (480, 480, 3)


def test_apply_dip_filter_handles_all_modes_and_rejects_none():
    img = np.linspace(0, 255, 64 * 64, dtype=np.uint8).reshape(64, 64)
    for mode in ("blur", "sharpen", "edge", "equalize"):
        out = apply_dip_filter(img, mode)
        assert out.shape == (64, 64)

    with pytest.raises(ValueError):
        apply_dip_filter(None, "blur")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        apply_dip_filter(img, "unknown_filter")


def test_class_weights_and_cnn_param_math():
    weights = compute_balanced_class_weights(FER2013_TRAIN_COUNTS)
    # Disgust (idx 1, n=436) should be ~16.55x heavier than Happy (idx 3, n=7215)
    ratio = weights[1] / weights[3]
    assert 16.4 < ratio < 16.7

    params = get_cnn_parameter_breakdown(img_size=48, num_classes=7)
    assert params["conv1_32"] == 320
    assert params["conv2_64"] == 18496
    assert params["dense_128"] == 819328
    assert params["dense_out"] == 903
    assert params["total"] == 839047
    assert (params["dense_128"] / params["total"]) > 0.975
