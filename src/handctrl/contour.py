"""El konturu, dışbükey örtü, dışbükeylik kusurları ve momentler (ders: şekil analizi)."""

from __future__ import annotations

import cv2
import numpy as np

from handctrl.config import ContourConfig
from handctrl.types import HandContour


def convexity_defects(contour: np.ndarray, hull_idx: np.ndarray) -> np.ndarray:
    """`cv2.convexityDefects`: kontur ile örtü arasındaki her girintinin başlangıç, bitiş,
    en derin nokta indeksini ve derinliğini (×256) verir (ders: dışbükeylik kusurları).

    Kendini kesen konturlarda OpenCV "örtü indeksleri monoton değil" hatası verebilir;
    indeksler sıralanıp yeniden denenir, yine olmazsa kusur yok sayılır.
    """
    if len(contour) < 4 or len(hull_idx) < 3:
        return np.empty((0, 4), np.int32)
    for idx in (hull_idx, np.sort(hull_idx, axis=0)):
        try:
            d = cv2.convexityDefects(contour, idx)
            return np.empty((0, 4), np.int32) if d is None else d.reshape(-1, 4)
        except cv2.error:
            continue
    return np.empty((0, 4), np.int32)


def find_hand_contour(mask: np.ndarray, cfg: ContourConfig) -> HandContour | None:
    """Maskedeki en büyük dış konturu analiz eder; kontur yoksa None.

    `cv2.findContours` sınır takibi (Suzuki-Abe) ile konturları çıkarır;
    `cv2.approxPolyDP` Douglas-Peucker ile konturu sadeleştirir;
    `cv2.convexHull` Sklansky algoritmasıyla dışbükey örtüyü bulur;
    `cv2.moments` alan ve ağırlık merkezini (m10/m00, m01/m00) verir.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    eps = cfg.approx_epsilon_ratio * cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps, True)
    m = cv2.moments(c)
    if m["m00"] <= 0:
        return None
    hull_idx = cv2.convexHull(c, returnPoints=False)
    hull = c[hull_idx.ravel()]
    return HandContour(
        contour=c,
        hull=hull,
        defects=convexity_defects(c, hull_idx),
        centroid=(m["m10"] / m["m00"], m["m01"] / m["m00"]),
        area=m["m00"],
        hull_area=cv2.contourArea(hull),
        bbox=cv2.boundingRect(c),
        moments=m,
    )
