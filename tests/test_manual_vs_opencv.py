"""Elle yazılmış NumPy sürümleri ↔ OpenCV karşılaştırması."""

import cv2
import numpy as np
import pytest

from handctrl.manual import color, components, histogram, morphology
from handctrl.synthetic import hand_mask


def test_ycrcb_within_one(rng):
    bgr = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    diff = np.abs(color.bgr_to_ycrcb(bgr).astype(int) - cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    assert diff.max() <= 1


def test_in_range_matches(rng):
    img = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    lo, hi = [0, 133, 77], [255, 173, 127]
    expected = cv2.inRange(img, np.array(lo, np.uint8), np.array(hi, np.uint8))
    assert np.array_equal(color.in_range(img, lo, hi), expected)


@pytest.mark.parametrize("size", [3, 5, 9])
@pytest.mark.parametrize("op", ["erode", "dilate", "opening", "closing"])
def test_morphology_matches(rng, noisy_hand_mask, size, op):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    cv_ops = {
        "erode": lambda m: cv2.erode(m, k),
        "dilate": lambda m: cv2.dilate(m, k),
        "opening": lambda m: cv2.morphologyEx(m, cv2.MORPH_OPEN, k),
        "closing": lambda m: cv2.morphologyEx(m, cv2.MORPH_CLOSE, k),
    }
    m = noisy_hand_mask[150:400, 300:600]  # kenara değen bölgeyle kenar kuralını da sına
    assert np.array_equal(getattr(morphology, op)(m, k), cv_ops[op](m))


def test_asymmetric_kernel_matches(rng):
    m = (rng.random((40, 50)) > 0.6).astype(np.uint8) * 255
    k = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], np.uint8)
    assert np.array_equal(morphology.erode(m, k), cv2.erode(m, k))
    assert np.array_equal(morphology.dilate(m, k), cv2.dilate(m, k))


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """İki etiketleme aynı bölmelemeyi mi tanımlıyor (etiket numaraları farklı olabilir)?"""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


@pytest.mark.parametrize("connectivity", [4, 8])
def test_components_match(rng, connectivity):
    m = (rng.random((80, 100)) > 0.55).astype(np.uint8) * 255
    n_cv, lab_cv = cv2.connectedComponents(m, connectivity=connectivity)
    n_np, lab_np = components.label(m, connectivity)
    assert n_np == n_cv
    assert _same_partition(lab_np, lab_cv)


def test_components_hand_with_specks(noisy_hand_mask):
    n_cv, lab_cv = cv2.connectedComponents(noisy_hand_mask, connectivity=8)
    n_np, lab_np = components.label(noisy_hand_mask, 8)
    assert n_np == n_cv and _same_partition(lab_np, lab_cv)


def test_hist1d_matches(rng):
    img = rng.integers(0, 256, (50, 70), dtype=np.uint8)
    for bins in (256, 32, 16):
        cv = cv2.calcHist([img], [0], None, [bins], [0, 256]).ravel()
        assert np.array_equal(histogram.hist1d(img, bins), cv)


def test_hist2d_matches(rng):
    img = rng.integers(0, 256, (50, 70, 3), dtype=np.uint8)
    cv = cv2.calcHist([img], [1, 2], None, [32, 32], [0, 256, 0, 256])
    np_h = histogram.hist2d(img[..., 1], img[..., 2], (32, 32))
    assert np.array_equal(np_h, cv)


def test_hand_mask_sanity():
    assert hand_mask(3).max() == 255
