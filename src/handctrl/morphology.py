"""Maske temizleme: medyan, açma, kapama, en büyük bileşen, delik doldurma, bilek kesimi."""

from __future__ import annotations

import cv2
import numpy as np

from handctrl.config import MorphologyConfig
from handctrl.manual import components as mcomp
from handctrl.manual import morphology as mmorph


def ellipse_kernel(size: int) -> np.ndarray:
    """Eliptik yapı elemanı (`cv2.getStructuringElement`): yönden bağımsız aşınma/genişleme."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def opening(mask: np.ndarray, size: int, manual: bool = False) -> np.ndarray:
    """Açma (erozyon → genişleme): küçük yanlış pozitif lekeleri siler (ders: morfoloji)."""
    k = ellipse_kernel(size)
    return mmorph.opening(mask, k) if manual else cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)


def closing(mask: np.ndarray, size: int, manual: bool = False) -> np.ndarray:
    """Kapama (genişleme → erozyon): el içindeki küçük delikleri kapatır (ders: morfoloji)."""
    k = ellipse_kernel(size)
    return mmorph.closing(mask, k) if manual else cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def largest_component(mask: np.ndarray, min_area: int, manual: bool = False) -> np.ndarray:
    """En büyük 8-bağlı bileşeni tutar; `min_area` altındaysa boş maske (el yok).

    `cv2.connectedComponentsWithStats` etiketlemeyle birlikte bileşen alanlarını verir
    (ders: bağlı bileşen analizi).
    """
    if manual:
        n, labels = mcomp.label(mask, 8)
        areas = mcomp.areas(labels, n)
    else:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
    if n <= 1:
        return np.zeros_like(mask)
    best = 1 + int(np.argmax(areas[1:]))
    if areas[best] < min_area:
        return np.zeros_like(mask)
    return (labels == best).astype(np.uint8) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Delik doldurma: kenardan `cv2.floodFill` ile dış arka plan boyanır; boyanmayan 0'lar
    deliktir ve maskeye eklenir (ders: bölge doldurma)."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def palm_circle(mask: np.ndarray) -> tuple[tuple[int, int], float]:
    """Avuç merkezi ve yarıçapı: `cv2.distanceTransform` her pikselin en yakın arka plana
    uzaklığıdır; maksimumu en büyük iç teğet dairenin merkezidir (ders: uzaklık dönüşümü)."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, radius, _, center = cv2.minMaxLoc(dist)
    return center, radius


def cut_wrist(mask: np.ndarray, ratio: float) -> np.ndarray:
    """Avuç merkezinin `ratio * r` altını (kol) siler. Kolun alttan girdiği varsayılır."""
    if not mask.any():
        return mask
    (_, cy), r = palm_circle(mask)
    out = mask.copy()
    out[int(cy + ratio * r) :, :] = 0
    return out


def clean_mask(mask: np.ndarray, cfg: MorphologyConfig) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Ham ten maskesini tek, deliksiz el bölgesine indirger; ara adımları döndürür."""
    steps: dict[str, np.ndarray] = {}
    m = cv2.medianBlur(mask, cfg.median_ksize)
    steps["medyan"] = m
    m = opening(m, cfg.open_ksize, cfg.use_manual)
    steps["acma"] = m
    m = closing(m, cfg.close_ksize, cfg.use_manual)
    steps["kapama"] = m
    m = largest_component(m, cfg.min_hand_area, cfg.use_manual)
    steps["en_buyuk_bilesen"] = m
    if cfg.fill_holes:
        m = fill_holes(m)
        steps["delik_doldurma"] = m
    if cfg.wrist_cut:
        m = cut_wrist(m, cfg.wrist_ratio)
        # kesim, ince bağlantıları koparabilir: yeniden en büyük bileşen
        m = largest_component(m, cfg.min_hand_area, cfg.use_manual)
        steps["bilek_kesimi"] = m
    return m, steps
