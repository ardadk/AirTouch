"""Yapay zekâ tabanlı el takibi (MediaPipe Hand Landmarker): klasik hattın alternatifi.

Dersin konusu olan klasik boru hattı `app.Pipeline` içindedir ve bu modülü kullanmaz.
Model 21 eklem noktası verir; hareketler bu noktalardan açıklanabilir geometrik kurallarla
(eklem açısı, uzaklık oranı) çıkarılır.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from handctrl.config import Config, LandmarkConfig, resolve_path
from handctrl.features import angle_deg
from handctrl.types import FrameResult, Gesture, HandFeatures
from handctrl.visualize import draw_overlay

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
    "float16/1/hand_landmarker.task"
)
# MediaPipe eklem indeksleri
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))  # (kök, orta eklem, uç)
PATTERNS = {
    (True, False, False, False): Gesture.POINT,
    (True, True, False, False): Gesture.TWO,
    (True, True, True, False): Gesture.THREE,
    (True, True, True, True): Gesture.PALM,
    (False, False, False, False): Gesture.FIST,
}


def extended_fingers(pts: np.ndarray, min_angle: float) -> tuple[bool, ...]:
    """İşaret-serçe parmakları açık mı: orta eklemdeki açı eşikten büyükse parmak düzdür.

    Açı elin dönüklüğünden etkilenmez. Başparmak, en kararsız parmak olduğu için sayılmaz.
    """
    return tuple(angle_deg(pts[m], pts[k], pts[t]) >= min_angle for k, m, t in FINGERS)


def pinch_ratio(pts: np.ndarray) -> float:
    """Başparmak ucu - işaret ucu uzaklığı / avuç boyu (kameraya uzaklıktan bağımsız)."""
    palm = float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]))
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])) / max(palm, 1e-6)


def index_reach(pts: np.ndarray) -> float:
    """İşaret ucunun bileğe uzaklığı / kökünün bileğe uzaklığı; yumrukta ~1'in altına iner."""
    root = float(np.linalg.norm(pts[INDEX_MCP] - pts[WRIST]))
    return float(np.linalg.norm(pts[INDEX_TIP] - pts[WRIST])) / max(root, 1e-6)


def classify_landmarks(pts: np.ndarray, cfg: LandmarkConfig, pinched: bool = False) -> Gesture:
    """21 eklem noktasından (21, 3) ham hareket etiketi.

    `pinched`: önceki karede çimdik vardı; bırakma eşiği daha yüksektir (histerezis), böylece
    sürüklerken tuş istemeden bırakılmaz. Tabloda olmayan şekiller NONE sayılır.
    """
    limit = cfg.pinch_exit if pinched else cfg.pinch_enter
    if pinch_ratio(pts) < limit and index_reach(pts) > cfg.pinch_min_reach:
        return Gesture.PINCH
    return PATTERNS.get(extended_fingers(pts, cfg.finger_extended_deg), Gesture.NONE)


class LandmarkPipeline:
    """`app.Pipeline` ile aynı arayüz: kare → FrameResult (hareket etiketi hazır gelir)."""

    bg = None  # klasik hattaki arka plan modelinin karşılığı yok

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg.landmark
        self.size = (cfg.capture.width, cfg.capture.height)
        path = resolve_path(self.cfg.model_file)
        if not path.exists():
            raise FileNotFoundError(f"El modeli yok: {path}\nŞuradan indirin: {MODEL_URL}")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp: Any = mp
        # Model bellekten verilir: Türkçe karakterli yollar sorun çıkarmasın.
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=self.cfg.min_detection_confidence,
            min_hand_presence_confidence=self.cfg.min_presence_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.last_ts = 0
        self.pinched = False

    def process(self, frame: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        w, h = self.size
        img = frame if frame.shape[:2] == (h, w) else cv2.resize(frame, (w, h))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # VIDEO modu kesin artan zaman damgası ister
        self.last_ts = max(self.last_ts + 1, int(time.monotonic() * 1000))
        res = self.detector.detect_for_video(image, self.last_ts)

        x0, y0, x1, y1 = self.cfg.tracking.active_rect
        roi = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        out = FrameResult(img, np.zeros((h, w), np.uint8), roi, None, None, gesture=Gesture.NONE)
        if res.hand_landmarks:
            pts = np.array([(p.x * w, p.y * h) for p in res.hand_landmarks[0]])
            world = np.array([(p.x, p.y, p.z) for p in res.hand_world_landmarks[0]])
            out.gesture = classify_landmarks(world, self.cfg, self.pinched)
            out.landmarks = pts
            # İmleç parmak ucunu değil işaret kökünü izler: çimdikte uç kayar, kök kaymaz.
            out.pointer = (float(pts[INDEX_MCP][0]), float(pts[INDEX_MCP][1]))
            center = pts[[WRIST, INDEX_MCP, MIDDLE_MCP, 17]].mean(axis=0)
            out.features = HandFeatures(
                finger_count=sum(extended_fingers(world, self.cfg.finger_extended_deg)),
                fingertip=(int(pts[INDEX_TIP][0]), int(pts[INDEX_TIP][1])),
                centroid=(int(center[0]), int(center[1])),
                area=0.0,
                solidity=0.0,
                far_ratio=0.0,
                orientation_deg=0.0,
            )
            out.pinch = pinch_ratio(world)
        self.pinched = out.gesture is Gesture.PINCH
        out.timings_ms["el_modeli"] = (time.perf_counter() - t0) * 1000
        out.steps = {"girdi": frame, "sonuc": draw_overlay(out)}
        return out

    def close(self) -> None:
        self.detector.close()
