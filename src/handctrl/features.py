"""El öznitelikleri: parmak sayısı, parmak ucu, solidity, yönelim (ders: şekil tanımlayıcıları)."""

from __future__ import annotations

import math

import numpy as np

from handctrl.config import FeaturesConfig
from handctrl.types import Defect, HandContour, HandFeatures


def angle_deg(far: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Kosinüs teoremi: başlangıç-kusur-bitiş üçgeninde kusur noktasındaki açı (derece).

    cos(θ) = (b² + c² - a²) / 2bc,  a = |başlangıç-bitiş|, b = |başlangıç-kusur|, c = |bitiş-kusur|
    """
    a = np.linalg.norm(end - start)
    b = np.linalg.norm(start - far)
    c = np.linalg.norm(end - far)
    if b == 0 or c == 0:
        return 180.0
    cos = (b * b + c * c - a * a) / (2 * b * c)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def orientation_deg(m: dict[str, float]) -> float:
    """İkinci dereceden merkezi momentlerden ana eksen açısı: θ = ½·atan2(2μ11, μ20 − μ02)."""
    return math.degrees(0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def extract_features(hc: HandContour, cfg: FeaturesConfig) -> HandFeatures:
    """Kontur analizinden parmak sayısı ve diğer öznitelikleri çıkarır.

    Parmak arası kusur: derinlik > oran·bbox_h, açı < eşik, kusur merkezin (pay ile) altında değil.
    Parmak sayısı = geçerli kusur + 1; kusur yoksa uzaklık oranı 1 parmak ile yumruğu ayırır.
    """
    pts = hc.contour.reshape(-1, 2).astype(np.float64)
    cx, cy = hc.centroid
    _, _, _, bh = hc.bbox
    min_depth = cfg.defect_min_depth_ratio * bh
    max_y = cy + cfg.defect_centroid_margin * bh  # y aşağı doğru büyür

    defects = []
    for s, e, f, d in hc.defects:
        start, end, far = pts[s], pts[e], pts[f]
        depth = d / 256.0
        ang = angle_deg(far, start, end)
        valid = depth > min_depth and ang < cfg.defect_max_angle_deg and far[1] <= max_y
        defects.append(
            Defect(
                start=(int(start[0]), int(start[1])),
                end=(int(end[0]), int(end[1])),
                far=(int(far[0]), int(far[1])),
                depth=depth,
                angle=ang,
                valid=valid,
            )
        )

    hull = hc.hull.reshape(-1, 2).astype(np.float64)
    dist = np.hypot(hull[:, 0] - cx, hull[:, 1] - cy)
    above = hull[:, 1] < cy
    if above.any():
        i = int(np.argmax(np.where(above, dist, -1)))
    else:
        i = int(np.argmin(hull[:, 1]))  # merkezin üstünde nokta yoksa en üstteki
    tip = hull[i]
    r_eq = math.sqrt(hc.area / math.pi)  # aynı alanlı dairenin yarıçapı
    far_ratio = float(dist[i] / r_eq) if r_eq > 0 else 0.0

    n_valid = sum(d.valid for d in defects)
    if n_valid:
        fingers = min(n_valid + 1, 5)
    else:
        fingers = 1 if far_ratio >= cfg.one_finger_ratio else 0

    return HandFeatures(
        finger_count=fingers,
        fingertip=(int(tip[0]), int(tip[1])),
        centroid=(int(cx), int(cy)),
        area=hc.area,
        solidity=hc.area / hc.hull_area if hc.hull_area > 0 else 0.0,
        far_ratio=far_ratio,
        orientation_deg=orientation_deg(hc.moments),
        defects=defects,
    )
