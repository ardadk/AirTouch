"""Ten rengi segmentasyonu: YCrCb eşikleme, HSV eşikleme, histogram geri izdüşümü."""

from __future__ import annotations

import cv2
import numpy as np

from handctrl.config import SegmentationConfig
from handctrl.manual import color as mcolor

# Cr ve Cb kanallarının değer aralıkları (calcHist/calcBackProject için)
CRCB_RANGES = [0, 256, 0, 256]


def to_ycrcb(bgr: np.ndarray, manual: bool = False) -> np.ndarray:
    """BGR → YCrCb (ders: renk uzayları).

    `cv2.cvtColor` parlaklığı (Y) renklilikten (Cr, Cb) ayırır.
    """
    return mcolor.bgr_to_ycrcb(bgr) if manual else cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)


def skin_mask_ycrcb(
    bgr: np.ndarray, lower: list[int], upper: list[int], manual: bool = False
) -> np.ndarray:
    """YCrCb uzayında sabit eşikli ten maskesi (ders: eşikleme). `cv2.inRange` çift eşik uygular."""
    ycrcb = to_ycrcb(bgr, manual)
    if manual:
        return mcolor.in_range(ycrcb, lower, upper)
    return cv2.inRange(ycrcb, np.array(lower, np.uint8), np.array(upper, np.uint8))


def skin_mask_hsv(bgr: np.ndarray, lower: list[int], upper: list[int]) -> np.ndarray:
    """HSV uzayında sabit eşikli ten maskesi (karşılaştırma için)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))


def back_project(bgr: np.ndarray, hist: np.ndarray, disc: int) -> np.ndarray:
    """Cr-Cb histogram geri izdüşümü (ders: histogram).

    `cv2.calcBackProject` her pikselin (Cr, Cb) kutusunun histogram değerini yazar: sonuç,
    pikselin ten olma olasılığıdır. Disk çekirdeğiyle konvolüsyon haritayı yumuşatır.
    """
    ycrcb = to_ycrcb(bgr)
    prob = cv2.calcBackProject([ycrcb], [1, 2], hist, CRCB_RANGES, 1)
    if disc > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disc, disc)).astype(np.float32)
        prob = cv2.filter2D(prob, -1, k / k.sum())
    return prob


def segment(
    bgr: np.ndarray, cfg: SegmentationConfig, hist: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Seçilen yönteme göre ikili ten maskesi (0/255) ve ara çıktılar."""
    debug: dict[str, np.ndarray] = {}
    if cfg.method == "backproject" and hist is not None:
        prob = back_project(bgr, hist, cfg.backproject_disc)
        debug["olasilik_haritasi"] = prob
        _, mask = cv2.threshold(prob, cfg.backproject_threshold, 255, cv2.THRESH_BINARY)
    elif cfg.method == "hsv":
        mask = skin_mask_hsv(bgr, cfg.hsv_lower, cfg.hsv_upper)
    else:
        mask = skin_mask_ycrcb(bgr, cfg.ycrcb_lower, cfg.ycrcb_upper, cfg.use_manual)
    return mask, debug
