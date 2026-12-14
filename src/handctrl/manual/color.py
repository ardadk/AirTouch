"""Renk uzayı dönüşümü ve eşikleme (ders: renk uzayları, nokta işlemleri)."""

from __future__ import annotations

import numpy as np


def bgr_to_ycrcb(bgr: np.ndarray) -> np.ndarray:
    """BGR → YCrCb, ITU-R BT.601 (OpenCV'nin 8 bit formülü).

    Y  = 0.299 R + 0.587 G + 0.114 B          (parlaklık)
    Cr = (R - Y) * 0.713 + 128                 (kırmızı renk farkı)
    Cb = (B - Y) * 0.564 + 128                 (mavi renk farkı)
    """
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    out = np.stack([y, cr, cb], axis=-1)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def in_range(img: np.ndarray, lower: list[int], upper: list[int]) -> np.ndarray:
    """Kanal bazlı çift eşikleme; tüm kanallar aralıktaysa 255 (cv2.inRange eşdeğeri)."""
    lo = np.asarray(lower, dtype=img.dtype)
    hi = np.asarray(upper, dtype=img.dtype)
    return np.all((img >= lo) & (img <= hi), axis=-1).astype(np.uint8) * 255
