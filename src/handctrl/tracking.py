"""İmleç izleme: aktif dikdörtgen → ekran doğrusal eşlemesi, One Euro yumuşatma, ölü bölge."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from handctrl.config import TrackingConfig
from handctrl.types import Point


class OneEuroFilter:
    """Hıza uyarlanan üstel hareketli ortalama (Casiez, Roussel, Vogel; CHI 2012).

    Kesim frekansı fc = min_cutoff + beta·|hız|: el yavaşken (titreme) fc düşük, çok
    yumuşatılır; hızlı harekette fc yükselir, gecikme kalkar. α = 1 / (1 + 1/(2π·fc·dt)).
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: np.ndarray | None = None
        self.dx = np.zeros(2)
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None:
            self.x, self.t = x.copy(), t
            return self.x
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = self.dx + a_d * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x

    def reset(self, x: np.ndarray, t: float) -> None:
        self.x, self.dx, self.t = x.copy(), np.zeros(2), t


class CursorTracker:
    """Kamera noktasını yumuşatılmış ekran koordinatına çevirir.

    Yumuşatma kamera pikselinde One Euro filtresiyle yapılır. Ölü bölge ("lastik bant"):
    filtrelenmiş nokta imlece `dead_zone_px` kamera pikselinden yakınsa imleç kıpırdamaz;
    uzaklaşırsa imleç yalnızca aşan kadar çekilir (küçük, hassas hareketler sıçramasız).
    Çapa (anchor) değişince (parmak ucu → ağırlık merkezi) imleç sıçramasın diye fark ofset
    olarak saklanır; parmak ucuna dönüldüğünde mutlak eşlemeye geri dönülür.
    `rewind` imleci yakın geçmişteki bir konuma geri alır (tık, el kapanmadan önceki yere).
    """

    def __init__(
        self, cfg: TrackingConfig, frame_size: tuple[int, int], screen_size: tuple[int, int]
    ) -> None:
        fw, fh = frame_size
        x0, y0, x1, y1 = cfg.active_rect
        self.src = np.array([x0 * fw, y0 * fh, x1 * fw, y1 * fh], np.float64)
        self.screen = np.array(screen_size, np.float64)
        self.scale = self.screen / (self.src[2:] - self.src[:2])  # ekran px / kamera px
        self.cfg = cfg
        self.filter = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self.cam: np.ndarray | None = None  # ölü bölge sonrası kamera noktası
        self.pos: np.ndarray | None = None  # ekran konumu
        self.anchor = "tip"
        self.offset = np.zeros(2)
        self.history: deque[tuple[float, np.ndarray]] = deque(maxlen=60)

    def map_to_screen(self, p: Point | np.ndarray) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.src[:2]) * self.scale

    def update(self, p: Point, anchor: str = "tip", now: float = 0.0) -> Point:
        raw = np.asarray(p, np.float64)
        if anchor != self.anchor:
            self.filter.reset(raw, now)  # yeni çapa: eski noktanın hızını taşıma
            self.cam = raw
            keep = self.pos is not None and anchor != "tip"
            self.offset = self.pos - self.map_to_screen(raw) if keep else np.zeros(2)
            self.anchor = anchor
        smooth = self.filter(raw, now)
        if self.cam is None:
            self.cam = smooth
        else:  # lastik bant: eşiği aşan kısım kadar ilerle, sıçrama yok
            d = smooth - self.cam
            n = float(np.linalg.norm(d))
            if n > self.cfg.dead_zone_px:
                self.cam = self.cam + d * (1 - self.cfg.dead_zone_px / n)
        m = self.cfg.screen_margin_px
        self.pos = np.clip(self.map_to_screen(self.cam) + self.offset, m, self.screen - 1 - m)
        if anchor == "tip":  # geçmiş yalnızca imlecin fareyi sürdüğü karelerden
            self.history.append((now, self.pos.copy()))
        return self.current()

    def reset(self) -> None:
        """Filtre ve geçmişi siler: sonraki nokta mutlak eşlemeyle, gecikmesiz başlar."""
        self.filter = OneEuroFilter(self.cfg.min_cutoff, self.cfg.beta, self.cfg.d_cutoff)
        self.cam = None
        self.anchor = "tip"
        self.offset = np.zeros(2)
        self.history.clear()

    def current(self) -> Point | None:
        return None if self.pos is None else (int(round(self.pos[0])), int(round(self.pos[1])))

    def rewind(self, t: float) -> Point | None:
        """İmleci `t` anındaki (veya en eski kayıtlı) parmak ucu konumuna geri alır."""
        if not self.history:
            return self.current()
        past = [pos for ts, pos in self.history if ts <= t]
        self.pos = (past[-1] if past else self.history[0][1]).copy()
        return self.current()
