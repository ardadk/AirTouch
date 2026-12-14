"""Sentetik el görüntüleri: avuç dairesi + n adet dikdörtgen parmak + kol.

Kamera olmadan test ve değerlendirme için kullanılır (testler, scripts/evaluate.py --synthetic).
"""

from __future__ import annotations

import cv2
import numpy as np

SKIN_BGR = (120, 150, 210)  # YCrCb ≈ (165, 160, 103): klasik ten aralığının içinde
BACKGROUND_BGR = (140, 110, 90)  # Cr ≈ 116: aralığın dışında (mavimsi gri)


def hand_mask(
    fingers: int,
    size: tuple[int, int] = (480, 640),
    center: tuple[int, int] | None = None,
    radius: int = 55,
    spread_deg: float = 30.0,
    tilt_deg: float = 0.0,
    arm: bool = True,
) -> np.ndarray:
    """0-5 parmaklı ikili el maskesi (0/255). Parmaklar yukarıyı gösterir, kol alttan girer."""
    h, w = size
    cx, cy = center if center is not None else (int(0.72 * w), int(0.55 * h))
    r = radius
    mask = np.zeros(size, np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    if arm:
        cv2.rectangle(mask, (cx - int(0.55 * r), cy), (cx + int(0.55 * r), h), 255, -1)
    half_w, length = 0.18 * r, 2.1 * r
    angles = (np.arange(fingers) - (fingers - 1) / 2) * spread_deg + tilt_deg
    for a in np.deg2rad(angles):
        d = np.array([np.sin(a), -np.cos(a)])  # parmak yönü (y aşağı)
        n = np.array([-d[1], d[0]])  # parmağa dik
        base = np.array([cx, cy]) + d * 0.5 * r
        tip = np.array([cx, cy]) + d * (length - half_w)
        poly = np.array([base + n * half_w, tip + n * half_w, tip - n * half_w, base - n * half_w])
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
        cv2.circle(mask, tuple(np.round(tip).astype(int)), int(half_w), 255, -1)
    return mask


def hand_frame(
    fingers: int | None,
    rng: np.random.Generator,
    size: tuple[int, int] = (480, 640),
    noise_sigma: float = 6.0,
    specks: int = 25,
    **mask_kwargs,
) -> np.ndarray:
    """Renkli sentetik kare: arka plan + ten renkli el + Gauss gürültüsü + küçük ten lekeleri.

    fingers=None: el yok (yalnızca arka plan ve lekeler).
    """
    img = np.empty((*size, 3), np.float32)
    img[:] = BACKGROUND_BGR
    if fingers is not None:
        img[hand_mask(fingers, size, **mask_kwargs) > 0] = SKIN_BGR
    h, w = size
    for _ in range(specks):  # açma işleminin silmesi gereken küçük yanlış pozitifler
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(1, 3)), SKIN_BGR, -1)
    img += rng.normal(0, noise_sigma, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def random_hand_kwargs(rng: np.random.Generator, size: tuple[int, int] = (480, 640)) -> dict:
    """Değerlendirme için rastgele ama makul el konumu, boyutu ve eğimi."""
    h, w = size
    r = int(rng.integers(45, 65))
    return {
        "center": (int(rng.integers(int(0.62 * w), int(0.82 * w))), int(rng.integers(230, 290))),
        "radius": r,
        "spread_deg": float(rng.uniform(24, 34)),
        "tilt_deg": float(rng.uniform(-12, 12)),
    }
