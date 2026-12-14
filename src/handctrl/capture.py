"""Görüntü kaynağı (kamera, video veya tek görüntü) ve FPS ölçümü."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def imread(path: str | Path) -> np.ndarray | None:
    """Unicode yol destekli imread (Windows'ta cv2.imread Türkçe karakterde başarısız olur)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class FrameSource:
    """Kamera indeksi, video dosyası veya tek görüntüden kare okur; isteğe bağlı ayna çevirir.

    Tek görüntü kaynağı her `read` çağrısında aynı kareyi döndürür (durağan sahne).
    `threaded` (yalnızca kamera): kareler arka planda okunur, `read` en yeni kareyi verir.
    Okuma (~17 ms bekleme) ile işleme paralel yürür; işleme gecikirse eski kare birikmez.
    """

    def __init__(
        self,
        source: int | str,
        width: int,
        height: int,
        mirror: bool,
        fps: float = 0,
        threaded: bool = False,
    ) -> None:
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.mirror = mirror
        self.is_live = isinstance(source, int)
        self._image: np.ndarray | None = None
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._latest: np.ndarray | None = None
        self._seq = self._taken = 0
        self._running = False
        if isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTS:
            self._image = imread(source)
            if self._image is None:
                raise FileNotFoundError(source)
            return
        if self.is_live and sys.platform == "win32":
            self._cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # MSMF'den çok daha hızlı açılır
        else:
            self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Kaynak açılamadı: {source}")
        if self.is_live:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps > 0:
                self._cap.set(cv2.CAP_PROP_FPS, fps)
            if threaded:
                self._running = True
                self._thread = threading.Thread(target=self._grab, name="capture", daemon=True)
                self._thread.start()

    def _grab(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            with self._cond:
                self._latest = frame if ok else None
                self._seq += 1
                if not ok:
                    self._running = False
                self._cond.notify_all()

    def read(self) -> np.ndarray | None:
        """Sonraki kareyi döndürür; kaynak bittiyse None."""
        if self._image is not None:
            frame = self._image.copy()
        elif self._thread is not None:
            with self._cond:  # bir önceki `read`ten sonra gelen ilk kareyi bekle
                if not self._cond.wait_for(lambda: self._seq != self._taken, timeout=2.0):
                    return None
                self._taken, frame = self._seq, self._latest
            if frame is None:
                return None
        else:
            ok, frame = self._cap.read()
            if not ok:
                return None
        return cv2.flip(frame, 1) if self.mirror else frame

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


class FPSCounter:
    """Son `window` karenin zaman damgalarından ortalama FPS."""

    def __init__(self, window: int = 30) -> None:
        self.times: deque[float] = deque(maxlen=window)

    def tick(self, now: float | None = None) -> float:
        self.times.append(time.perf_counter() if now is None else now)
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])
