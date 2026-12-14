"""Arka plan çıkarma (MOG2) ve Haar kaskadı ile yüz maskeleme (durumlu)."""

from __future__ import annotations

import cv2
import numpy as np

from handctrl.config import BackgroundConfig
from handctrl.morphology import ellipse_kernel
from handctrl.types import Box


class BackgroundSubtractor:
    """`cv2.createBackgroundSubtractorMOG2`: her piksel bir Gauss karışımıyla modellenir; modele
    uymayan pikseller ön plandır (ders: hareket tespiti / arka plan modelleme).

    İlk `warmup_frames` karede tam öğrenme, sonra düşük öğrenme hızı: hareketsiz tutulan el
    hemen arka plana karışmaz.
    """

    def __init__(self, cfg: BackgroundConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.history, varThreshold=self.cfg.var_threshold, detectShadows=False
        )
        self.frames = 0

    @property
    def ready(self) -> bool:
        return self.frames >= self.cfg.warmup_frames

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        """Ön plan (hareket) maskesi 0/255; elin iç kısmı için genişletilir."""
        lr = -1 if not self.ready else self.cfg.learning_rate
        self.frames += 1
        fg = self.model.apply(bgr, learningRate=lr)
        return cv2.dilate(fg, ellipse_kernel(self.cfg.fg_dilate))


class FaceMasker:
    """Haar kaskadı (Viola-Jones) ile yüz tespiti: `CascadeClassifier.detectMultiScale`
    integral görüntü üzerinde Haar benzeri özniteliklerle kayan pencere sınıflandırması yapar
    (ders: öznitelik tabanlı nesne tespiti). Bulunan yüz ve boyun bölgesi maskeden silinir.
    """

    def __init__(self, cfg: BackgroundConfig) -> None:
        self.cfg = cfg
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"Haar kaskadı yüklenemedi: {path}")
        self.frame_no = 0
        self.boxes: list[Box] = []

    def detect(self, bgr: np.ndarray) -> list[Box]:
        """Her `face_every_n` karede bir tespit; arada son sonuç kullanılır."""
        c = self.cfg
        if self.frame_no % c.face_every_n == 0:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, None, fx=c.face_scale, fy=c.face_scale)
            small = cv2.equalizeHist(small)
            found = self.cascade.detectMultiScale(
                small,
                scaleFactor=c.face_scale_factor,
                minNeighbors=c.face_min_neighbors,
                minSize=(c.face_min_size, c.face_min_size),
            )
            h, w = bgr.shape[:2]
            self.boxes = []
            for x, y, fw, fh in found:
                x, y, fw, fh = (v / c.face_scale for v in (x, y, fw, fh))
                mx, my = c.face_margin * fw, c.face_margin * fh
                self.boxes.append(
                    (
                        max(0, int(x - mx)),
                        max(0, int(y - my)),
                        min(w, int(x + fw + mx)),
                        min(h, int(y + fh + my + c.face_neck * fh)),
                    )
                )
        self.frame_no += 1
        return self.boxes

    def apply(self, bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[Box]]:
        boxes = self.detect(bgr)
        if not boxes:
            return mask, boxes
        out = mask.copy()
        for x0, y0, x1, y1 in boxes:
            out[y0:y1, x0:x1] = 0
        return out, boxes
