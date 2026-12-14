"""Önişleme: yeniden boyutlandırma, yumuşatma (bulanıklaştırma) ve aktif ROI."""

from __future__ import annotations

import cv2
import numpy as np

from handctrl.config import PreprocessConfig
from handctrl.types import Box


def resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Kareyi hedef boyuta getirir (INTER_AREA: küçültmede örtüşmeyi azaltan alan ortalaması)."""
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def blur(frame: np.ndarray, method: str, ksize: int) -> np.ndarray:
    """Uzamsal alçak geçiren filtre (ders: konvolüsyon ve yumuşatma).

    gaussian: `cv2.GaussianBlur` Gauss çekirdeğiyle konvolüsyon; median: `cv2.medianBlur`
    sıralama istatistiği filtresi, tuz-biber gürültüsünü kenarları koruyarak siler.
    """
    if method == "gaussian":
        return cv2.GaussianBlur(frame, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(frame, ksize)
    return frame


def roi_box(shape: tuple[int, ...], roi: list[float]) -> Box:
    """Normalize ROI'yi piksel kutusuna (x0, y0, x1, y1) çevirir."""
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def apply_roi(mask: np.ndarray, box: Box) -> np.ndarray:
    """ROI dışını sıfırlar (koordinatlar tam kare düzeninde kalır)."""
    x0, y0, x1, y1 = box
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return out


def preprocess(
    frame: np.ndarray, cfg: PreprocessConfig, width: int, height: int
) -> tuple[np.ndarray, Box]:
    """Yeniden boyutlandır + bulanıklaştır; ROI kutusunu döndürür."""
    img = blur(resize(frame, width, height), cfg.blur, cfg.blur_ksize)
    return img, roi_box(img.shape, cfg.roi)
