"""Ten rengi kalibrasyonu: kullanıcının elinden Cr-Cb histogramı öğrenme (ders: histogram)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from handctrl.capture import FrameSource
from handctrl.config import CalibrationConfig, Config, resolve_path
from handctrl.manual import histogram as mhist
from handctrl.preprocess import preprocess
from handctrl.segmentation import CRCB_RANGES, back_project, to_ycrcb
from handctrl.types import Box, Rect

WINDOW = "HandCtrl - kalibrasyon"


def sample_boxes(roi: Box, cfg: CalibrationConfig) -> list[Rect]:
    """ROI içinde ızgara biçiminde örnek kutuları (x, y, w, h)."""
    x0, y0, x1, y1 = roi
    ax0, ay0, ax1, ay1 = cfg.box_area
    rows, cols = cfg.box_grid
    s = cfg.box_size
    boxes = []
    for i in range(rows):
        for j in range(cols):
            fx = ax0 + (ax1 - ax0) * (j + 0.5) / cols
            fy = ay0 + (ay1 - ay0) * (i + 0.5) / rows
            cx, cy = int(x0 + fx * (x1 - x0)), int(y0 + fy * (y1 - y0))
            boxes.append((cx - s // 2, cy - s // 2, s, s))
    return boxes


def compute_skin_hist(
    bgr: np.ndarray, boxes: list[Rect], bins: list[int], manual: bool = False
) -> np.ndarray:
    """Kutulardaki piksellerin Cr-Cb 2B histogramı (ham sayımlar, float32).

    `cv2.calcHist` seçili kanalların ortak dağılımını düzgün kutularda sayar.
    """
    ycrcb = to_ycrcb(bgr)
    pixels = np.concatenate([ycrcb[y : y + h, x : x + w].reshape(-1, 3) for x, y, w, h in boxes])
    if manual:
        return mhist.hist2d(pixels[:, 1], pixels[:, 2], tuple(bins))
    return cv2.calcHist([pixels.reshape(-1, 1, 3)], [1, 2], None, list(bins), CRCB_RANGES)


def normalize_hist(hist: np.ndarray) -> np.ndarray:
    """Histogramı 0-255 aralığına ölçekler (min-max): geri izdüşüm doğrudan olasılık verir."""
    return cv2.normalize(hist, None, 0, 255, cv2.NORM_MINMAX)


def save_hist(path: str | Path, hist: np.ndarray) -> None:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, hist)


def load_hist(path: str | Path) -> np.ndarray | None:
    p = resolve_path(path)
    return np.load(p).astype(np.float32) if p.exists() else None


def calibrate_interactive(source: FrameSource, cfg: Config) -> np.ndarray | None:
    """Kullanıcı elini kutulara koyar; SPACE örnek ekler, ENTER kaydeder, q iptal eder.

    Birden fazla örnek birikir (farklı açı/ışık); sağda canlı geri izdüşüm önizlemesi.
    """
    print("Kalibrasyon: elinizi kutuların üzerine koyun. SPACE: örnek al, ENTER: bitir, q: iptal")
    acc: np.ndarray | None = None
    n = 0
    w, h = cfg.capture.width, cfg.capture.height
    try:
        while True:
            frame = source.read()
            if frame is None:
                return None
            img, roi = preprocess(frame, cfg.preprocess, w, h)
            boxes = sample_boxes(roi, cfg.calibration)
            vis = img.copy()
            for x, y, bw, bh in boxes:
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 1)
            msg = f"SPACE: ornek ({n})  ENTER: bitir  q: iptal"
            cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if acc is not None:
                prob = back_project(img, normalize_hist(acc), cfg.segmentation.backproject_disc)
                vis = np.hstack([vis, cv2.cvtColor(prob, cv2.COLOR_GRAY2BGR)])
            cv2.imshow(WINDOW, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                hist = compute_skin_hist(
                    img, boxes, cfg.calibration.bins, cfg.calibration.use_manual
                )
                acc = hist if acc is None else acc + hist
                n += 1
            elif key == 13 and acc is not None:
                hist = normalize_hist(acc)
                save_hist(cfg.calibration.hist_file, hist)
                print(f"Histogram kaydedildi: {resolve_path(cfg.calibration.hist_file)}")
                return hist
            elif key in (ord("q"), 27):
                return None
    finally:
        cv2.destroyWindow(WINDOW)
