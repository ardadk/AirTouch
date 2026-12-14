"""Histogram hesaplama (ders: histogram işlemleri).

Düzgün aralıklı kutularda kutu indeksi = (değer - alt) * kutu_sayısı // (üst - alt);
sayım `np.bincount` ile yapılır (`cv2.calcHist` eşdeğeri).
"""

from __future__ import annotations

import numpy as np


def _bin_index(values: np.ndarray, bins: int, lo: int, hi: int) -> np.ndarray:
    return (values.astype(np.int64) - lo) * bins // (hi - lo)


def hist1d(channel: np.ndarray, bins: int = 256, rng: tuple[int, int] = (0, 256)) -> np.ndarray:
    """Tek kanallı histogram, (bins,) float32."""
    idx = _bin_index(channel.ravel(), bins, *rng)
    return np.bincount(idx, minlength=bins).astype(np.float32)


def hist2d(
    a: np.ndarray,
    b: np.ndarray,
    bins: tuple[int, int],
    ranges: tuple[int, int, int, int] = (0, 256, 0, 256),
) -> np.ndarray:
    """İki kanallı ortak histogram, (bins_a, bins_b) float32."""
    ia = _bin_index(a.ravel(), bins[0], ranges[0], ranges[1])
    ib = _bin_index(b.ravel(), bins[1], ranges[2], ranges[3])
    flat = np.bincount(ia * bins[1] + ib, minlength=bins[0] * bins[1])
    return flat.reshape(bins).astype(np.float32)
