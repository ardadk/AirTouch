"""İkili morfoloji (ders: matematiksel morfoloji).

Yapı elemanının her "1" konumu için görüntü kaydırılır; erozyonda kaydırılmış kopyaların
AND'i, genişlemede OR'u alınır. Kenar kuralı OpenCV ile aynıdır: erozyonda görüntü dışı
1, genişlemede 0 sayılır (kenarlar ne aşınır ne büyür).
"""

from __future__ import annotations

import numpy as np


def _apply(mask: np.ndarray, kernel: np.ndarray, erode: bool) -> np.ndarray:
    m = mask > 0
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2  # çapa: çekirdek merkezi
    padded = np.pad(m, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)), constant_values=erode)
    h, w = m.shape
    out = np.full_like(m, erode)
    for dy, dx in zip(*np.nonzero(kernel), strict=True):
        shifted = padded[dy : dy + h, dx : dx + w]
        out = (out & shifted) if erode else (out | shifted)
    return out.astype(np.uint8) * 255


def erode(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Erozyon: piksel, yapı elemanının kapsadığı tüm pikseller 1 ise 1 kalır."""
    return _apply(mask, kernel, erode=True)


def dilate(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Genişleme: yapı elemanının kapsadığı piksellerden biri 1 ise 1 olur."""
    return _apply(mask, kernel, erode=False)


def opening(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Açma = erozyon → genişleme: yapı elemanından küçük nesneleri siler."""
    return dilate(erode(mask, kernel), kernel)


def closing(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Kapama = genişleme → erozyon: küçük delik ve boşlukları doldurur."""
    return erode(dilate(mask, kernel), kernel)
